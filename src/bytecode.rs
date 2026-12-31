//! AZAAB's native `.azbc` (`AZBC1`) portable bytecode format and compiler.
//!
//! Compiles a verified AZAAB program + optional verified `.azm` Flash weights
//! directly into AZAAB's own compact binary bytecode with NO C compiler needed.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::ast::{
    AssignTarget, BinaryOp, Block, Expr, ExprKind, FunctionDecl, ScalarType, Stmt, Type, UnaryOp,
};
use crate::azm::{dtype_to_tag, fnv1a_64, resolve_weight_path, tag_to_dtype, AzmTensor};
use crate::budget::BudgetReport;
use crate::diagnostics::{Diagnostic, DiagnosticKind};
use crate::lut::{select_kernel, TernaryKernel};
use crate::sema::CheckedProgram;

pub const AZBC_MAGIC: &[u8; 4] = b"AZBC";
pub const AZBC_VERSION: u16 = 1;

#[derive(Debug, Clone)]
pub struct BcConst {
    pub name: String,
    pub dtype: ScalarType,
    pub dims: Vec<usize>,
    pub data: Vec<u8>,
    /// Present for `StreamTensor`: path to backing `.azm` file streamed chunk-by-chunk from Flash/disk.
    pub stream_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BcCapability {
    pub device: String,
    pub method: String,
    pub param_types: Vec<BcParamType>,
    pub ret_dtype: Option<ScalarType>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BcParamType {
    Scalar(ScalarType),
    Ref {
        mutable: bool,
        dtype: ScalarType,
        bytes: usize,
        elems: usize,
    },
}

#[derive(Debug, Clone)]
pub struct BcFunction {
    pub name: String,
    pub param_count: usize,
    pub frame_bytes: usize,
    pub code: Vec<Op>,
}

#[derive(Debug, Clone)]
pub enum Op {
    PushI32(i32),
    PushF32(f32),
    PushBool(bool),
    /// Push a buffer handle referencing a Flash constant (`is_const = true`) or frame slot.
    PushHandle {
        is_const: bool,
        /// For `is_const`: constant index. For local: byte offset inside frame.
        id: u32,
        dtype: ScalarType,
        elems: u32,
    },
    /// Push the handle stored in a parameter register.
    LoadParamVal {
        idx: u16,
    },
    StoreParamVal {
        idx: u16,
    },
    LoadLocalScalar {
        offset: u32,
        dtype: ScalarType,
    },
    StoreLocalScalar {
        offset: u32,
        dtype: ScalarType,
    },
    ZeroLocal {
        offset: u32,
        bytes: u32,
    },
    /// Read element from a tensor handle (indices popped in reverse order).
    /// Stack before: [handle, idx_0, ..., idx_{rank-1}] -> pushes scalar value.
    LoadTensorElem {
        dtype: ScalarType,
        dims: Vec<u32>,
    },
    /// Store element into a tensor handle.
    /// Stack before: [handle, idx_0, ..., idx_{rank-1}, value] -> pops all.
    StoreTensorElem {
        dtype: ScalarType,
        dims: Vec<u32>,
    },
    /// Native multiplication-free BitNet ternary dot product (`t2` matrix x vector -> `i32`).
    /// Stack before: [w_handle, row_i32, x_handle] -> pushes i32 result.
    TdotMulFree {
        rows: u32,
        cols: u32,
        x_dtype: ScalarType,
    },
    /// Stack before: [x_handle] -> pushes u32 argmax index.
    Argmax {
        dtype: ScalarType,
        len: u32,
    },
    /// Fused zero-allocation BitNet SWAR matrix-vector multiply.
    /// Stack before: [w_handle, x_handle, out_handle] -> writes out[0..rows].
    TmatvecSwar {
        rows: u32,
        cols: u32,
        x_dtype: ScalarType,
    },
    /// Safe integer clamp: Stack before: [value, lo, hi] -> pushes clamped i32.
    ClampI32,
    /// Compiler-compiled T-MAC 256-entry byte-lookup ternary matvec.
    /// Stack before: [w_handle, x_handle, out_handle] -> writes out[0..rows].
    TmatvecLut {
        rows: u32,
        cols: u32,
        x_dtype: ScalarType,
    },
    /// Bounded Flash/SSD-paged ternary matvec streaming `chunk_rows` at a time.
    /// Stack before: [w_handle, x_handle, out_handle] -> writes out[0..rows].
    StreamMatvec {
        rows: u32,
        cols: u32,
        chunk_rows: u32,
        x_dtype: ScalarType,
    },
    /// HDC bitwise XOR bind: [a, b, out]
    HyperBind {
        bytes: u32,
    },
    /// HDC cyclic bit-rotate permute: [a, shift_i32, out]
    HyperPermute {
        bits: u32,
    },
    /// HDC Hamming distance similarity: [a, b] -> pushes u32 distance.
    HyperSim {
        bytes: u32,
    },
    /// HDC single bit set: [target, idx_i32, bit_i32]
    HyperSet {
        bits: u32,
    },
    AddI32,
    SubI32,
    MulI32,
    DivI32,
    RemI32,
    NegI32,
    AddF32,
    SubF32,
    MulF32,
    DivF32,
    NegF32,
    CmpEq,
    CmpNotEq,
    CmpLt,
    CmpLtEq,
    CmpGt,
    CmpGtEq,
    And,
    Or,
    Not,
    Cast(ScalarType),
    Jmp(u32),
    JmpIfFalse(u32),
    Call {
        fn_idx: u32,
        arg_count: u16,
    },
    CapCall {
        cap_idx: u32,
        arg_count: u16,
    },
    Pop,
    Ret,
    RetUnit,
    Halt,
}

#[derive(Debug, Clone)]
pub struct BytecodeModule {
    pub budget_bytes: u64,
    pub peak_data_bytes: usize,
    pub flash_bytes: usize,
    pub entry_fn: u32,
    pub consts: Vec<BcConst>,
    pub capabilities: Vec<BcCapability>,
    pub functions: Vec<BcFunction>,
    pub checksum: u64,
}

impl BytecodeModule {
    pub fn format_summary(&self, path: &Path) -> String {
        let total_ops: usize = self.functions.iter().map(|f| f.code.len()).sum();
        let mut out = String::new();
        out.push_str(&format!("AZBC1 bytecode module: {}\n", path.display()));
        out.push_str(&format!(
            "  ram_budget    : {} B (verified peak {} B)\n",
            self.budget_bytes, self.peak_data_bytes
        ));
        out.push_str(&format!(
            "  flash_consts  : {} const(s), {} B\n",
            self.consts.len(),
            self.flash_bytes
        ));
        out.push_str(&format!(
            "  capabilities  : {}\n",
            if self.capabilities.is_empty() {
                "(none, pure compute sandbox)".to_string()
            } else {
                self.capabilities
                    .iter()
                    .map(|c| format!("{}.{}", c.device, c.method))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        ));
        out.push_str(&format!(
            "  functions     : {} ({} VM instructions total)\n",
            self.functions.len(),
            total_ops
        ));
        out.push_str(&format!(
            "  checksum      : 0x{:016x} (FNV-1a verified)\n",
            self.checksum
        ));
        out
    }

    /// Human-readable bytecode disassembler for auditing `.azbc` binaries.
    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        out.push_str("=== AZAAB AZBC1 DISASSEMBLY ===\n");
        out.push_str(&format!(
            "ram_budget: {} B | peak: {} B | flash: {} B | checksum: 0x{:016x}\n",
            self.budget_bytes, self.peak_data_bytes, self.flash_bytes, self.checksum
        ));
        out.push_str("\n[const_pool]\n");
        if self.consts.is_empty() {
            out.push_str("  (empty)\n");
        } else {
            for (i, c) in self.consts.iter().enumerate() {
                out.push_str(&format!(
                    "  const#{} {} : Tensor[{}, {:?}] ({} B)\n",
                    i,
                    c.name,
                    c.dtype,
                    c.dims,
                    c.data.len()
                ));
            }
        }
        out.push_str("\n[capability_allowlist]\n");
        if self.capabilities.is_empty() {
            out.push_str("  (none, pure compute sandbox)\n");
        } else {
            for (i, cap) in self.capabilities.iter().enumerate() {
                out.push_str(&format!("  cap#{} {}.{}\n", i, cap.device, cap.method));
            }
        }
        for (fi, f) in self.functions.iter().enumerate() {
            out.push_str(&format!(
                "\nfn#{} {} (params={}, frame={} B, ops={}):\n",
                fi,
                f.name,
                f.param_count,
                f.frame_bytes,
                f.code.len()
            ));
            for (pc, op) in f.code.iter().enumerate() {
                out.push_str(&format!("  {:04}  {:?}\n", pc, op));
            }
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&self.budget_bytes.to_le_bytes());
        body.extend_from_slice(&(self.peak_data_bytes as u64).to_le_bytes());
        body.extend_from_slice(&(self.flash_bytes as u64).to_le_bytes());
        body.extend_from_slice(&self.entry_fn.to_le_bytes());

        // Constants
        body.extend_from_slice(&(self.consts.len() as u32).to_le_bytes());
        for c in &self.consts {
            write_str(&mut body, &c.name);
            body.push(dtype_to_tag(c.dtype));
            body.push(c.dims.len() as u8);
            for &d in &c.dims {
                body.extend_from_slice(&(d as u32).to_le_bytes());
            }
            match &c.stream_path {
                Some(p) => {
                    body.push(1);
                    write_str(&mut body, p);
                }
                None => body.push(0),
            }
            body.extend_from_slice(&(c.data.len() as u32).to_le_bytes());
            body.extend_from_slice(&c.data);
        }

        // Capabilities
        body.extend_from_slice(&(self.capabilities.len() as u32).to_le_bytes());
        for cap in &self.capabilities {
            write_str(&mut body, &cap.device);
            write_str(&mut body, &cap.method);
            body.push(cap.param_types.len() as u8);
            for pt in &cap.param_types {
                match pt {
                    BcParamType::Scalar(s) => {
                        body.push(0);
                        body.push(dtype_to_tag(*s));
                    }
                    BcParamType::Ref {
                        mutable,
                        dtype,
                        bytes,
                        elems,
                    } => {
                        body.push(if *mutable { 2 } else { 1 });
                        body.push(dtype_to_tag(*dtype));
                        body.extend_from_slice(&(*bytes as u32).to_le_bytes());
                        body.extend_from_slice(&(*elems as u32).to_le_bytes());
                    }
                }
            }
            match cap.ret_dtype {
                Some(s) => {
                    body.push(1);
                    body.push(dtype_to_tag(s));
                }
                None => body.push(0),
            }
        }

        // Functions
        body.extend_from_slice(&(self.functions.len() as u32).to_le_bytes());
        for f in &self.functions {
            write_str(&mut body, &f.name);
            body.extend_from_slice(&(f.param_count as u16).to_le_bytes());
            body.extend_from_slice(&(f.frame_bytes as u32).to_le_bytes());
            body.extend_from_slice(&(f.code.len() as u32).to_le_bytes());
            for op in &f.code {
                encode_op(&mut body, op);
            }
        }

        let checksum = fnv1a_64(&body);
        let mut out = Vec::with_capacity(16 + body.len());
        out.extend_from_slice(AZBC_MAGIC);
        out.extend_from_slice(&AZBC_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Diagnostic> {
        if bytes.len() < 16 {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "invalid .azbc file: header too short",
                None,
            ));
        }
        if &bytes[0..4] != AZBC_MAGIC {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "invalid .azbc file: bad magic header (expected `AZBC`)",
                None,
            ));
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != AZBC_VERSION {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    "unsupported .azbc version {} (expected {})",
                    ver, AZBC_VERSION
                ),
                None,
            ));
        }
        let stored_checksum = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let body = &bytes[16..];
        let actual_checksum = fnv1a_64(body);
        if actual_checksum != stored_checksum {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    ".azbc integrity checksum mismatch: stored 0x{:016x}, computed 0x{:016x}",
                    stored_checksum, actual_checksum
                ),
                None,
            )
            .with_help("the bytecode file was corrupted or tampered with; recompile with `azaab build --target azbc`"));
        }

        let mut r = Reader { data: body, pos: 0 };
        let budget_bytes = r.read_u64()?;
        let peak_data_bytes = r.read_u64()? as usize;
        let flash_bytes = r.read_u64()? as usize;
        let entry_fn = r.read_u32()?;

        let const_count = r.read_u32()? as usize;
        let mut consts = Vec::with_capacity(const_count);
        for _ in 0..const_count {
            let name = r.read_str()?;
            let dtype = r.read_dtype()?;
            let rank = r.read_u8()? as usize;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(r.read_u32()? as usize);
            }
            let has_stream = r.read_u8()?;
            let stream_path = if has_stream == 1 {
                Some(r.read_str()?)
            } else {
                None
            };
            let dlen = r.read_u32()? as usize;
            let data = r.read_slice(dlen)?.to_vec();
            consts.push(BcConst {
                name,
                dtype,
                dims,
                data,
                stream_path,
            });
        }

        let cap_count = r.read_u32()? as usize;
        let mut capabilities = Vec::with_capacity(cap_count);
        for _ in 0..cap_count {
            let device = r.read_str()?;
            let method = r.read_str()?;
            let pcount = r.read_u8()? as usize;
            let mut param_types = Vec::with_capacity(pcount);
            for _ in 0..pcount {
                let kind = r.read_u8()?;
                let dtype = r.read_dtype()?;
                if kind == 0 {
                    param_types.push(BcParamType::Scalar(dtype));
                } else {
                    let b = r.read_u32()? as usize;
                    let e = r.read_u32()? as usize;
                    param_types.push(BcParamType::Ref {
                        mutable: kind == 2,
                        dtype,
                        bytes: b,
                        elems: e,
                    });
                }
            }
            let has_ret = r.read_u8()?;
            let ret_dtype = if has_ret == 1 {
                Some(r.read_dtype()?)
            } else {
                None
            };
            capabilities.push(BcCapability {
                device,
                method,
                param_types,
                ret_dtype,
            });
        }

        let fn_count = r.read_u32()? as usize;
        let mut functions = Vec::with_capacity(fn_count);
        for _ in 0..fn_count {
            let name = r.read_str()?;
            let param_count = r.read_u16()? as usize;
            let frame_bytes = r.read_u32()? as usize;
            let code_len = r.read_u32()? as usize;
            let mut code = Vec::with_capacity(code_len);
            for _ in 0..code_len {
                code.push(decode_op(&mut r)?);
            }
            functions.push(BcFunction {
                name,
                param_count,
                frame_bytes,
                code,
            });
        }

        Ok(Self {
            budget_bytes,
            peak_data_bytes,
            flash_bytes,
            entry_fn,
            consts,
            capabilities,
            functions,
            checksum: actual_checksum,
        })
    }

    pub fn save_file(&self, path: &Path) -> Result<(), Diagnostic> {
        fs::write(path, self.to_bytes()).map_err(|e| {
            Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to write .azbc file `{}`: {}", path.display(), e),
                None,
            )
        })
    }

    pub fn load_file(path: &Path) -> Result<Self, Diagnostic> {
        let bytes = fs::read(path).map_err(|e| {
            Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to read .azbc file `{}`: {}", path.display(), e),
                None,
            )
        })?;
        Self::from_bytes(&bytes)
    }
}

pub fn compile_to_bytecode(
    checked: &CheckedProgram,
    report: &BudgetReport,
    loaded_consts: &HashMap<String, AzmTensor>,
    source_path: Option<&Path>,
) -> Result<BytecodeModule, Diagnostic> {
    let mut consts = Vec::new();
    let mut const_index: HashMap<String, (u32, Type)> = HashMap::new();
    let mut flash_bytes = 0usize;

    for c in &checked.program.consts {
        let idx = consts.len() as u32;
        let (dtype, dims, data, stream_path) = match &c.ty {
            Type::StreamTensor {
                elem, rows, cols, ..
            } => {
                let sp = match (&c.value.kind, source_path) {
                    (ExprKind::Load(wref), Some(src_p)) => {
                        Some(resolve_weight_path(src_p, wref).display().to_string())
                    }
                    (ExprKind::Load(wref), None) => Some(wref.clone()),
                    _ => None,
                };
                flash_bytes = flash_bytes.saturating_add(c.ty.flash_bytes());
                // Keep StreamTensor payload on disk instead of embedding it in bytecode.
                (*elem, vec![*rows, *cols], Vec::new(), sp)
            }
            Type::Tensor { elem, dims } => {
                let payload = if let Some(azm) = loaded_consts.get(&c.name) {
                    azm.payload.clone()
                } else {
                    vec![0u8; c.ty.byte_size()]
                };
                flash_bytes = flash_bytes.saturating_add(payload.len());
                (*elem, dims.clone(), payload, None)
            }
            Type::Hyper { bits } => {
                let payload = vec![0u8; bits.div_ceil(8)];
                flash_bytes = flash_bytes.saturating_add(payload.len());
                (ScalarType::U32, vec![*bits], payload, None)
            }
            Type::Scalar(s) => {
                let v = eval_const_i32(&c.value);
                let data = match s {
                    ScalarType::I32 => v.to_le_bytes().to_vec(),
                    ScalarType::U32 => (v as u32).to_le_bytes().to_vec(),
                    ScalarType::I8 | ScalarType::T2 | ScalarType::Bool => vec![v as u8],
                    ScalarType::F32 | ScalarType::F16 => (v as f32).to_le_bytes().to_vec(),
                };
                flash_bytes = flash_bytes.saturating_add(data.len());
                (*s, vec![1usize], data, None)
            }
            _ => continue,
        };
        const_index.insert(c.name.clone(), (idx, c.ty.clone()));
        consts.push(BcConst {
            name: c.name.clone(),
            dtype,
            dims,
            data,
            stream_path,
        });
    }

    let mut capabilities = Vec::new();
    let mut cap_index: HashMap<(String, String), u32> = HashMap::new();
    for dev in &checked.program.devices {
        for m in &dev.methods {
            let idx = capabilities.len() as u32;
            let param_types = m
                .params
                .iter()
                .map(|p| match &p.ty {
                    Type::Scalar(s) => BcParamType::Scalar(*s),
                    Type::Ref { mutable, inner } => {
                        let dtype = match inner.as_ref() {
                            Type::Tensor { elem, .. } => *elem,
                            Type::Scalar(s) => *s,
                            _ => ScalarType::I8,
                        };
                        BcParamType::Ref {
                            mutable: *mutable,
                            dtype,
                            bytes: inner.byte_size(),
                            elems: inner.element_count(),
                        }
                    }
                    _ => BcParamType::Scalar(ScalarType::I32),
                })
                .collect();
            let ret_dtype = match &m.ret_type {
                Type::Scalar(s) => Some(*s),
                _ => None,
            };
            cap_index.insert((dev.name.clone(), m.name.clone()), idx);
            capabilities.push(BcCapability {
                device: dev.name.clone(),
                method: m.name.clone(),
                param_types,
                ret_dtype,
            });
        }
    }

    let mut fn_index: HashMap<String, u32> = HashMap::new();
    for (i, f) in checked.program.functions.iter().enumerate() {
        fn_index.insert(f.name.clone(), i as u32);
    }

    let entry_fn = *fn_index.get("main").ok_or_else(|| {
        Diagnostic::new(DiagnosticKind::Codegen, "missing `main` entry point", None)
    })?;

    let mut functions = Vec::new();
    for f in &checked.program.functions {
        let mut fc = FnCompiler {
            checked,
            const_index: &const_index,
            cap_index: &cap_index,
            fn_index: &fn_index,
            vars: Vec::new(),
            params: HashMap::new(),
            code: Vec::new(),
            next_offset: 0,
            peak_offset: 0,
        };
        let bc_fn = fc.compile(f);
        functions.push(bc_fn);
    }

    let mut module = BytecodeModule {
        budget_bytes: report.budget_bytes,
        peak_data_bytes: report.peak_data_bytes,
        flash_bytes,
        entry_fn,
        consts,
        capabilities,
        functions,
        checksum: 0,
    };
    let encoded = module.to_bytes();
    module.checksum = u64::from_le_bytes(encoded[8..16].try_into().unwrap());
    Ok(module)
}

#[derive(Debug, Clone)]
enum VarLoc {
    Local { offset: u32, ty: Type },
    Param { idx: u16, ty: Type },
}

struct FnCompiler<'a> {
    checked: &'a CheckedProgram,
    const_index: &'a HashMap<String, (u32, Type)>,
    cap_index: &'a HashMap<(String, String), u32>,
    fn_index: &'a HashMap<String, u32>,
    vars: Vec<HashMap<String, VarLoc>>,
    params: HashMap<String, u16>,
    code: Vec<Op>,
    next_offset: u32,
    peak_offset: u32,
}

impl<'a> FnCompiler<'a> {
    fn compile(&mut self, func: &FunctionDecl) -> BcFunction {
        self.vars.push(HashMap::new());
        for (i, p) in func.params.iter().enumerate() {
            let idx = i as u16;
            self.params.insert(p.name.clone(), idx);
            self.vars.last_mut().unwrap().insert(
                p.name.clone(),
                VarLoc::Param {
                    idx,
                    ty: p.ty.clone(),
                },
            );
        }

        self.emit_block(&func.body);

        if func.name == "main" {
            self.code.push(Op::Halt);
        } else if !matches!(self.code.last(), Some(Op::Ret | Op::RetUnit)) {
            self.code.push(Op::RetUnit);
        }

        BcFunction {
            name: func.name.clone(),
            param_count: func.params.len(),
            frame_bytes: self.peak_offset as usize,
            code: std::mem::take(&mut self.code),
        }
    }

    fn alloc_local(&mut self, name: &str, ty: Type) -> u32 {
        let size = ty.byte_size() as u32;
        let off = self.next_offset;
        self.next_offset = self.next_offset.saturating_add(size);
        if self.next_offset > self.peak_offset {
            self.peak_offset = self.next_offset;
        }
        self.vars
            .last_mut()
            .unwrap()
            .insert(name.to_string(), VarLoc::Local { offset: off, ty });
        off
    }

    fn lookup(&self, name: &str) -> Option<VarLoc> {
        for scope in self.vars.iter().rev() {
            if let Some(loc) = scope.get(name) {
                return Some(loc.clone());
            }
        }
        None
    }

    fn emit_block(&mut self, block: &Block) {
        let saved_offset = self.next_offset;
        self.vars.push(HashMap::new());
        for stmt in &block.stmts {
            self.emit_stmt(stmt);
        }
        self.vars.pop();
        self.next_offset = saved_offset;
    }

    fn emit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { name, ty, init, .. } => {
                let resolved_ty = ty
                    .clone()
                    .or_else(|| self.checked.expr_types.get(&init.span.offset).cloned())
                    .unwrap_or(Type::Scalar(ScalarType::I32));
                let off = self.alloc_local(name, resolved_ty.clone());
                match &resolved_ty {
                    Type::Tensor { .. } | Type::Hyper { .. } => {
                        self.code.push(Op::ZeroLocal {
                            offset: off,
                            bytes: resolved_ty.byte_size() as u32,
                        });
                    }
                    Type::Scalar(s) => {
                        if matches!(init.kind, ExprKind::Zeros) {
                            self.code.push(Op::ZeroLocal {
                                offset: off,
                                bytes: s.byte_size() as u32,
                            });
                        } else {
                            self.emit_expr(init);
                            self.code.push(Op::StoreLocalScalar {
                                offset: off,
                                dtype: *s,
                            });
                        }
                    }
                    _ => {}
                }
            }
            Stmt::Assign { target, value, .. } => match target {
                AssignTarget::Var { name, .. } => {
                    self.emit_expr(value);
                    match self.lookup(name) {
                        Some(VarLoc::Local {
                            offset,
                            ty: Type::Scalar(s),
                        }) => {
                            self.code.push(Op::StoreLocalScalar { offset, dtype: s });
                        }
                        Some(VarLoc::Param { idx, .. }) => {
                            self.code.push(Op::StoreParamVal { idx });
                        }
                        _ => {
                            self.code.push(Op::Pop);
                        }
                    }
                }
                AssignTarget::Index { name, indices, .. } => {
                    let ty_opt = self.push_handle_for(name);
                    if let Some(ty) = ty_opt {
                        if let Some((elem, dims)) = ty.strip_ref().as_tensor() {
                            for idx_e in indices {
                                self.emit_expr(idx_e);
                            }
                            self.emit_expr(value);
                            self.code.push(Op::StoreTensorElem {
                                dtype: elem,
                                dims: dims.iter().map(|&d| d as u32).collect(),
                            });
                        }
                    }
                }
            },
            Stmt::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                // Loop index uses a 4-byte VM register slot (does NOT count toward budget_bytes in proof).
                let saved_off = self.next_offset;
                self.vars.push(HashMap::new());
                let idx_off = self.alloc_local(var, Type::Scalar(ScalarType::I32));
                self.emit_expr(start);
                self.code.push(Op::StoreLocalScalar {
                    offset: idx_off,
                    dtype: ScalarType::I32,
                });

                let loop_start = self.code.len() as u32;
                self.code.push(Op::LoadLocalScalar {
                    offset: idx_off,
                    dtype: ScalarType::I32,
                });
                self.emit_expr(end);
                self.code.push(Op::CmpLt);
                let jmp_exit_pos = self.code.len();
                self.code.push(Op::JmpIfFalse(0));

                self.emit_block(body);

                self.code.push(Op::LoadLocalScalar {
                    offset: idx_off,
                    dtype: ScalarType::I32,
                });
                self.code.push(Op::PushI32(1));
                self.code.push(Op::AddI32);
                self.code.push(Op::StoreLocalScalar {
                    offset: idx_off,
                    dtype: ScalarType::I32,
                });
                self.code.push(Op::Jmp(loop_start));

                let exit_pc = self.code.len() as u32;
                self.code[jmp_exit_pos] = Op::JmpIfFalse(exit_pc);

                self.vars.pop();
                self.next_offset = saved_off;
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.emit_expr(cond);
                let jmp_else = self.code.len();
                self.code.push(Op::JmpIfFalse(0));
                self.emit_block(then_branch);
                if let Some(eb) = else_branch {
                    let jmp_end = self.code.len();
                    self.code.push(Op::Jmp(0));
                    let else_pc = self.code.len() as u32;
                    self.code[jmp_else] = Op::JmpIfFalse(else_pc);
                    self.emit_block(eb);
                    let end_pc = self.code.len() as u32;
                    self.code[jmp_end] = Op::Jmp(end_pc);
                } else {
                    let end_pc = self.code.len() as u32;
                    self.code[jmp_else] = Op::JmpIfFalse(end_pc);
                }
            }
            Stmt::Par { left, right, .. } => {
                // Both branches verified statically race-free; execute cleanly inside fixed arena.
                self.emit_block(left);
                self.emit_block(right);
            }
            Stmt::Return { value, .. } => match value {
                Some(e) => {
                    self.emit_expr(e);
                    self.code.push(Op::Ret);
                }
                None => {
                    self.code.push(Op::RetUnit);
                }
            },
            Stmt::Expr { expr, .. } => {
                let returns_val = !matches!(
                    self.checked.expr_types.get(&expr.span.offset),
                    Some(Type::Unit) | None
                );
                self.emit_expr(expr);
                if returns_val {
                    self.code.push(Op::Pop);
                }
            }
        }
    }

    fn emit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Int(v) => self.code.push(Op::PushI32(*v as i32)),
            ExprKind::Float(v) => self.code.push(Op::PushF32(*v as f32)),
            ExprKind::Bool(b) => self.code.push(Op::PushBool(*b)),
            ExprKind::Str(_) | ExprKind::Load(_) | ExprKind::Zeros => {
                self.code.push(Op::PushI32(0))
            }
            ExprKind::Var(name) => match self.lookup(name) {
                Some(VarLoc::Local {
                    offset,
                    ty: Type::Scalar(s),
                }) => {
                    self.code.push(Op::LoadLocalScalar { offset, dtype: s });
                }
                Some(VarLoc::Param { idx, .. }) => {
                    self.code.push(Op::LoadParamVal { idx });
                }
                _ => {
                    let _ = self.push_handle_for(name);
                }
            },
            ExprKind::Borrow { name, .. } => {
                let _ = self.push_handle_for(name);
            }
            ExprKind::Index { name, indices } => {
                if let Some(ty) = self.push_handle_for(name) {
                    if let Some((elem, dims)) = ty.strip_ref().as_tensor() {
                        for idx_e in indices {
                            self.emit_expr(idx_e);
                        }
                        self.code.push(Op::LoadTensorElem {
                            dtype: elem,
                            dims: dims.iter().map(|&d| d as u32).collect(),
                        });
                    }
                }
            }
            ExprKind::Unary { op, operand } => {
                self.emit_expr(operand);
                let is_float = matches!(
                    self.checked.expr_types.get(&expr.span.offset),
                    Some(Type::Scalar(ScalarType::F32 | ScalarType::F16))
                );
                match op {
                    UnaryOp::Neg if is_float => self.code.push(Op::NegF32),
                    UnaryOp::Neg => self.code.push(Op::NegI32),
                    UnaryOp::Not => self.code.push(Op::Not),
                }
            }
            ExprKind::Binary { op, left, right } => {
                self.emit_expr(left);
                self.emit_expr(right);
                let is_float = matches!(
                    self.checked.expr_types.get(&left.span.offset),
                    Some(Type::Scalar(ScalarType::F32 | ScalarType::F16))
                );
                let ins = match op {
                    BinaryOp::Add if is_float => Op::AddF32,
                    BinaryOp::Sub if is_float => Op::SubF32,
                    BinaryOp::Mul if is_float => Op::MulF32,
                    BinaryOp::Div if is_float => Op::DivF32,
                    BinaryOp::Add => Op::AddI32,
                    BinaryOp::Sub => Op::SubI32,
                    BinaryOp::Mul => Op::MulI32,
                    BinaryOp::Div => Op::DivI32,
                    BinaryOp::Rem => Op::RemI32,
                    BinaryOp::Eq => Op::CmpEq,
                    BinaryOp::NotEq => Op::CmpNotEq,
                    BinaryOp::Lt => Op::CmpLt,
                    BinaryOp::LtEq => Op::CmpLtEq,
                    BinaryOp::Gt => Op::CmpGt,
                    BinaryOp::GtEq => Op::CmpGtEq,
                    BinaryOp::And => Op::And,
                    BinaryOp::Or => Op::Or,
                };
                self.code.push(ins);
            }
            ExprKind::Cast { target, operand } => {
                self.emit_expr(operand);
                self.code.push(Op::Cast(*target));
            }
            ExprKind::Call { name, args } => {
                for a in args {
                    self.emit_expr(a);
                }
                if let Some(&fn_idx) = self.fn_index.get(name) {
                    self.code.push(Op::Call {
                        fn_idx,
                        arg_count: args.len() as u16,
                    });
                }
            }
            ExprKind::MethodCall {
                object,
                method,
                args,
            } => {
                for a in args {
                    self.emit_expr(a);
                }
                if let Some(&cap_idx) = self.cap_index.get(&(object.clone(), method.clone())) {
                    self.code.push(Op::CapCall {
                        cap_idx,
                        arg_count: args.len() as u16,
                    });
                }
            }
            ExprKind::Argmax(operand) => {
                self.emit_expr(operand);
                let (dtype, len) = match self.checked.expr_types.get(&operand.span.offset) {
                    Some(t) => t
                        .strip_ref()
                        .as_tensor()
                        .map(|(e, d)| (e, d.iter().copied().product::<usize>() as u32))
                        .unwrap_or((ScalarType::I32, 0)),
                    None => (ScalarType::I32, 0),
                };
                self.code.push(Op::Argmax { dtype, len });
            }
            ExprKind::Tdot {
                weights,
                row,
                input,
            } => {
                let w_ty = self.push_handle_for(weights);
                let (rows, cols) = w_ty
                    .as_ref()
                    .and_then(|t| t.strip_ref().as_tensor())
                    .map(|(_, d)| (d[0] as u32, d[1] as u32))
                    .unwrap_or((0, 0));
                self.emit_expr(row);
                self.emit_expr(input);
                let x_dtype = self
                    .checked
                    .expr_types
                    .get(&input.span.offset)
                    .and_then(|t| t.strip_ref().as_tensor())
                    .map(|(e, _)| e)
                    .unwrap_or(ScalarType::T2);
                self.code.push(Op::TdotMulFree {
                    rows,
                    cols,
                    x_dtype,
                });
            }
            ExprKind::Tmatvec {
                weights,
                input,
                output,
            } => {
                let w_ty = self.push_handle_for(weights);
                let (rows, cols) = w_ty
                    .as_ref()
                    .and_then(|t| t.strip_ref().as_tensor())
                    .map(|(_, d)| (d[0] as u32, d[1] as u32))
                    .unwrap_or((0, 0));
                self.emit_expr(input);
                self.emit_expr(output);
                let x_dtype = self
                    .checked
                    .expr_types
                    .get(&input.span.offset)
                    .and_then(|t| t.strip_ref().as_tensor())
                    .map(|(e, _)| e)
                    .unwrap_or(ScalarType::T2);
                // Automatic compiler decision: pick T-MAC LUT when table setup amortizes, else SWAR.
                match select_kernel(rows as usize, cols as usize) {
                    TernaryKernel::Lut => self.code.push(Op::TmatvecLut {
                        rows,
                        cols,
                        x_dtype,
                    }),
                    TernaryKernel::Swar => self.code.push(Op::TmatvecSwar {
                        rows,
                        cols,
                        x_dtype,
                    }),
                }
            }
            ExprKind::TmatvecLut {
                weights,
                input,
                output,
            } => {
                let w_ty = self.push_handle_for(weights);
                let (rows, cols) = w_ty
                    .as_ref()
                    .and_then(|t| t.strip_ref().as_tensor())
                    .map(|(_, d)| (d[0] as u32, d[1] as u32))
                    .unwrap_or((0, 0));
                self.emit_expr(input);
                self.emit_expr(output);
                let x_dtype = self
                    .checked
                    .expr_types
                    .get(&input.span.offset)
                    .and_then(|t| t.strip_ref().as_tensor())
                    .map(|(e, _)| e)
                    .unwrap_or(ScalarType::T2);
                self.code.push(Op::TmatvecLut {
                    rows,
                    cols,
                    x_dtype,
                });
            }
            ExprKind::StreamMatvec {
                weights,
                input,
                output,
            } => {
                let w_ty = self.push_handle_for(weights);
                let (rows, cols, chunk_rows) = match w_ty.as_ref().map(|t| t.strip_ref()) {
                    Some(Type::StreamTensor {
                        rows,
                        cols,
                        chunk_rows,
                        ..
                    }) => (*rows as u32, *cols as u32, *chunk_rows as u32),
                    _ => (0, 0, 1),
                };
                self.emit_expr(input);
                self.emit_expr(output);
                let x_dtype = self
                    .checked
                    .expr_types
                    .get(&input.span.offset)
                    .and_then(|t| t.strip_ref().as_tensor())
                    .map(|(e, _)| e)
                    .unwrap_or(ScalarType::T2);
                self.code.push(Op::StreamMatvec {
                    rows,
                    cols,
                    chunk_rows,
                    x_dtype,
                });
            }
            ExprKind::Hbind { a, b, output } => {
                self.emit_expr(a);
                self.emit_expr(b);
                self.emit_expr(output);
                let bytes = self.hyper_bytes_of(a);
                self.code.push(Op::HyperBind { bytes });
            }
            ExprKind::Hpermute { a, shift, output } => {
                self.emit_expr(a);
                self.emit_expr(shift);
                self.emit_expr(output);
                let bits = self.hyper_bits_of(a);
                self.code.push(Op::HyperPermute { bits });
            }
            ExprKind::Hsim { a, b } => {
                self.emit_expr(a);
                self.emit_expr(b);
                let bytes = self.hyper_bytes_of(a);
                self.code.push(Op::HyperSim { bytes });
            }
            ExprKind::Hset { target, idx, bit } => {
                self.emit_expr(target);
                self.emit_expr(idx);
                self.emit_expr(bit);
                let bits = self.hyper_bits_of(target);
                self.code.push(Op::HyperSet { bits });
            }
            ExprKind::Clamp { value, lo, hi } => {
                self.emit_expr(value);
                self.emit_expr(lo);
                self.emit_expr(hi);
                self.code.push(Op::ClampI32);
            }
        }
    }

    fn hyper_bits_of(&self, expr: &Expr) -> u32 {
        match self.checked.expr_types.get(&expr.span.offset) {
            Some(t) => match t.strip_ref() {
                Type::Hyper { bits } => *bits as u32,
                _ => 0,
            },
            None => 0,
        }
    }

    fn hyper_bytes_of(&self, expr: &Expr) -> u32 {
        self.hyper_bits_of(expr).div_ceil(8)
    }

    fn push_handle_for(&mut self, name: &str) -> Option<Type> {
        if let Some(loc) = self.lookup(name) {
            match loc {
                VarLoc::Local { offset, ty } => {
                    let dtype = match &ty {
                        Type::Tensor { elem, .. } => *elem,
                        Type::Scalar(s) => *s,
                        _ => ScalarType::I8,
                    };
                    self.code.push(Op::PushHandle {
                        is_const: false,
                        id: offset,
                        dtype,
                        elems: ty.element_count() as u32,
                    });
                    Some(ty)
                }
                VarLoc::Param { idx, ty } => {
                    self.code.push(Op::LoadParamVal { idx });
                    Some(ty)
                }
            }
        } else if let Some((c_idx, c_ty)) = self.const_index.get(name) {
            let dtype = match c_ty {
                Type::Tensor { elem, .. } => *elem,
                Type::Scalar(s) => *s,
                _ => ScalarType::I8,
            };
            self.code.push(Op::PushHandle {
                is_const: true,
                id: *c_idx,
                dtype,
                elems: c_ty.element_count() as u32,
            });
            Some(c_ty.clone())
        } else {
            None
        }
    }
}

fn eval_const_i32(expr: &Expr) -> i32 {
    match &expr.kind {
        ExprKind::Int(v) => *v as i32,
        ExprKind::Unary {
            op: UnaryOp::Neg,
            operand,
        } => -eval_const_i32(operand),
        ExprKind::Bool(b) => i32::from(*b),
        _ => 0,
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u16).to_le_bytes());
    out.extend_from_slice(b);
}

fn encode_op(out: &mut Vec<u8>, op: &Op) {
    match op {
        Op::PushI32(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        Op::PushF32(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
        Op::PushBool(b) => {
            out.push(3);
            out.push(u8::from(*b));
        }
        Op::PushHandle {
            is_const,
            id,
            dtype,
            elems,
        } => {
            out.push(4);
            out.push(u8::from(*is_const));
            out.extend_from_slice(&id.to_le_bytes());
            out.push(dtype_to_tag(*dtype));
            out.extend_from_slice(&elems.to_le_bytes());
        }
        Op::LoadParamVal { idx } => {
            out.push(5);
            out.extend_from_slice(&idx.to_le_bytes());
        }
        Op::StoreParamVal { idx } => {
            out.push(6);
            out.extend_from_slice(&idx.to_le_bytes());
        }
        Op::LoadLocalScalar { offset, dtype } => {
            out.push(7);
            out.extend_from_slice(&offset.to_le_bytes());
            out.push(dtype_to_tag(*dtype));
        }
        Op::StoreLocalScalar { offset, dtype } => {
            out.push(8);
            out.extend_from_slice(&offset.to_le_bytes());
            out.push(dtype_to_tag(*dtype));
        }
        Op::ZeroLocal { offset, bytes } => {
            out.push(9);
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&bytes.to_le_bytes());
        }
        Op::LoadTensorElem { dtype, dims } => {
            out.push(10);
            out.push(dtype_to_tag(*dtype));
            out.push(dims.len() as u8);
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
        }
        Op::StoreTensorElem { dtype, dims } => {
            out.push(11);
            out.push(dtype_to_tag(*dtype));
            out.push(dims.len() as u8);
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
        }
        Op::TdotMulFree {
            rows,
            cols,
            x_dtype,
        } => {
            out.push(12);
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&cols.to_le_bytes());
            out.push(dtype_to_tag(*x_dtype));
        }
        Op::Argmax { dtype, len } => {
            out.push(13);
            out.push(dtype_to_tag(*dtype));
            out.extend_from_slice(&len.to_le_bytes());
        }
        Op::TmatvecSwar {
            rows,
            cols,
            x_dtype,
        } => {
            out.push(14);
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&cols.to_le_bytes());
            out.push(dtype_to_tag(*x_dtype));
        }
        Op::ClampI32 => out.push(15),
        Op::TmatvecLut {
            rows,
            cols,
            x_dtype,
        } => {
            out.push(16);
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&cols.to_le_bytes());
            out.push(dtype_to_tag(*x_dtype));
        }
        Op::StreamMatvec {
            rows,
            cols,
            chunk_rows,
            x_dtype,
        } => {
            out.push(17);
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&cols.to_le_bytes());
            out.extend_from_slice(&chunk_rows.to_le_bytes());
            out.push(dtype_to_tag(*x_dtype));
        }
        Op::HyperBind { bytes } => {
            out.push(18);
            out.extend_from_slice(&bytes.to_le_bytes());
        }
        Op::HyperPermute { bits } => {
            out.push(19);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        Op::HyperSim { bytes } => {
            out.push(49);
            out.extend_from_slice(&bytes.to_le_bytes());
        }
        Op::HyperSet { bits } => {
            out.push(50);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        Op::AddI32 => out.push(20),
        Op::SubI32 => out.push(21),
        Op::MulI32 => out.push(22),
        Op::DivI32 => out.push(23),
        Op::RemI32 => out.push(24),
        Op::NegI32 => out.push(25),
        Op::AddF32 => out.push(26),
        Op::SubF32 => out.push(27),
        Op::MulF32 => out.push(28),
        Op::DivF32 => out.push(29),
        Op::NegF32 => out.push(30),
        Op::CmpEq => out.push(31),
        Op::CmpNotEq => out.push(32),
        Op::CmpLt => out.push(33),
        Op::CmpLtEq => out.push(34),
        Op::CmpGt => out.push(35),
        Op::CmpGtEq => out.push(36),
        Op::And => out.push(37),
        Op::Or => out.push(38),
        Op::Not => out.push(39),
        Op::Cast(dt) => {
            out.push(40);
            out.push(dtype_to_tag(*dt));
        }
        Op::Jmp(pc) => {
            out.push(41);
            out.extend_from_slice(&pc.to_le_bytes());
        }
        Op::JmpIfFalse(pc) => {
            out.push(42);
            out.extend_from_slice(&pc.to_le_bytes());
        }
        Op::Call { fn_idx, arg_count } => {
            out.push(43);
            out.extend_from_slice(&fn_idx.to_le_bytes());
            out.extend_from_slice(&arg_count.to_le_bytes());
        }
        Op::CapCall { cap_idx, arg_count } => {
            out.push(44);
            out.extend_from_slice(&cap_idx.to_le_bytes());
            out.extend_from_slice(&arg_count.to_le_bytes());
        }
        Op::Pop => out.push(45),
        Op::Ret => out.push(46),
        Op::RetUnit => out.push(47),
        Op::Halt => out.push(48),
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn read_slice(&mut self, n: usize) -> Result<&'a [u8], Diagnostic> {
        if self.pos + n > self.data.len() {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "truncated .azbc bytecode stream",
                None,
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8, Diagnostic> {
        Ok(self.read_slice(1)?[0])
    }
    fn read_u16(&mut self) -> Result<u16, Diagnostic> {
        Ok(u16::from_le_bytes(self.read_slice(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, Diagnostic> {
        Ok(u32::from_le_bytes(self.read_slice(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, Diagnostic> {
        Ok(i32::from_le_bytes(self.read_slice(4)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, Diagnostic> {
        Ok(f32::from_le_bytes(self.read_slice(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, Diagnostic> {
        Ok(u64::from_le_bytes(self.read_slice(8)?.try_into().unwrap()))
    }
    fn read_str(&mut self) -> Result<String, Diagnostic> {
        let len = self.read_u16()? as usize;
        let bytes = self.read_slice(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::Security,
                "invalid UTF-8 string in .azbc file",
                None,
            )
        })
    }
    fn read_dtype(&mut self) -> Result<ScalarType, Diagnostic> {
        let tag = self.read_u8()?;
        tag_to_dtype(tag).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::Security,
                format!("invalid dtype tag {} in .azbc file", tag),
                None,
            )
        })
    }
}

fn decode_op(r: &mut Reader<'_>) -> Result<Op, Diagnostic> {
    match r.read_u8()? {
        1 => Ok(Op::PushI32(r.read_i32()?)),
        2 => Ok(Op::PushF32(r.read_f32()?)),
        3 => Ok(Op::PushBool(r.read_u8()? != 0)),
        4 => {
            let is_const = r.read_u8()? != 0;
            let id = r.read_u32()?;
            let dtype = r.read_dtype()?;
            let elems = r.read_u32()?;
            Ok(Op::PushHandle {
                is_const,
                id,
                dtype,
                elems,
            })
        }
        5 => Ok(Op::LoadParamVal { idx: r.read_u16()? }),
        6 => Ok(Op::StoreParamVal { idx: r.read_u16()? }),
        7 => Ok(Op::LoadLocalScalar {
            offset: r.read_u32()?,
            dtype: r.read_dtype()?,
        }),
        8 => Ok(Op::StoreLocalScalar {
            offset: r.read_u32()?,
            dtype: r.read_dtype()?,
        }),
        9 => Ok(Op::ZeroLocal {
            offset: r.read_u32()?,
            bytes: r.read_u32()?,
        }),
        10 => {
            let dtype = r.read_dtype()?;
            let rank = r.read_u8()? as usize;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(r.read_u32()?);
            }
            Ok(Op::LoadTensorElem { dtype, dims })
        }
        11 => {
            let dtype = r.read_dtype()?;
            let rank = r.read_u8()? as usize;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(r.read_u32()?);
            }
            Ok(Op::StoreTensorElem { dtype, dims })
        }
        12 => Ok(Op::TdotMulFree {
            rows: r.read_u32()?,
            cols: r.read_u32()?,
            x_dtype: r.read_dtype()?,
        }),
        13 => Ok(Op::Argmax {
            dtype: r.read_dtype()?,
            len: r.read_u32()?,
        }),
        14 => Ok(Op::TmatvecSwar {
            rows: r.read_u32()?,
            cols: r.read_u32()?,
            x_dtype: r.read_dtype()?,
        }),
        15 => Ok(Op::ClampI32),
        16 => Ok(Op::TmatvecLut {
            rows: r.read_u32()?,
            cols: r.read_u32()?,
            x_dtype: r.read_dtype()?,
        }),
        17 => Ok(Op::StreamMatvec {
            rows: r.read_u32()?,
            cols: r.read_u32()?,
            chunk_rows: r.read_u32()?,
            x_dtype: r.read_dtype()?,
        }),
        18 => Ok(Op::HyperBind {
            bytes: r.read_u32()?,
        }),
        19 => Ok(Op::HyperPermute {
            bits: r.read_u32()?,
        }),
        49 => Ok(Op::HyperSim {
            bytes: r.read_u32()?,
        }),
        50 => Ok(Op::HyperSet {
            bits: r.read_u32()?,
        }),
        20 => Ok(Op::AddI32),
        21 => Ok(Op::SubI32),
        22 => Ok(Op::MulI32),
        23 => Ok(Op::DivI32),
        24 => Ok(Op::RemI32),
        25 => Ok(Op::NegI32),
        26 => Ok(Op::AddF32),
        27 => Ok(Op::SubF32),
        28 => Ok(Op::MulF32),
        29 => Ok(Op::DivF32),
        30 => Ok(Op::NegF32),
        31 => Ok(Op::CmpEq),
        32 => Ok(Op::CmpNotEq),
        33 => Ok(Op::CmpLt),
        34 => Ok(Op::CmpLtEq),
        35 => Ok(Op::CmpGt),
        36 => Ok(Op::CmpGtEq),
        37 => Ok(Op::And),
        38 => Ok(Op::Or),
        39 => Ok(Op::Not),
        40 => Ok(Op::Cast(r.read_dtype()?)),
        41 => Ok(Op::Jmp(r.read_u32()?)),
        42 => Ok(Op::JmpIfFalse(r.read_u32()?)),
        43 => Ok(Op::Call {
            fn_idx: r.read_u32()?,
            arg_count: r.read_u16()?,
        }),
        44 => Ok(Op::CapCall {
            cap_idx: r.read_u32()?,
            arg_count: r.read_u16()?,
        }),
        45 => Ok(Op::Pop),
        46 => Ok(Op::Ret),
        47 => Ok(Op::RetUnit),
        48 => Ok(Op::Halt),
        other => Err(Diagnostic::new(
            DiagnosticKind::Security,
            format!("unknown .azbc opcode {}", other),
            None,
        )),
    }
}
