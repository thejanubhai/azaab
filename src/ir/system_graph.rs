use crate::ast::{ExprKind, Type};
use crate::sema::CheckedProgram;

/// Level 1 IR: System Graph
/// Declares the program's trust boundary, RAM budget, Flash constant inventory,
/// declared device capabilities, function call DAG, and verified acyclicity.
#[derive(Debug, Clone)]
pub struct SystemGraph {
    pub budget_bytes: u64,
    pub budget_display: String,
    pub flash_consts: Vec<FlashConstNode>,
    pub total_flash_bytes: usize,
    pub capabilities: Vec<CapabilityNode>,
    pub functions: Vec<CallGraphNode>,
    pub call_order: Vec<String>,
    pub acyclic: bool,
}

#[derive(Debug, Clone)]
pub struct FlashConstNode {
    pub name: String,
    pub ty: Type,
    pub flash_bytes: usize,
    pub packing: &'static str,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct CapabilityNode {
    pub device: String,
    pub method: String,
    pub signature: String,
    pub used: bool,
}

#[derive(Debug, Clone)]
pub struct CallGraphNode {
    pub name: String,
    pub params: Vec<String>,
    pub ret_type: String,
    pub callees: Vec<String>,
    pub device_calls: Vec<String>,
}

pub fn lower_system_graph(checked: &CheckedProgram) -> SystemGraph {
    let prog = &checked.program;
    let budget_display = format!("{} {}", prog.budget.raw_value, prog.budget.unit.as_str());

    let mut flash_consts = Vec::new();
    let mut total_flash_bytes = 0usize;
    for c in &prog.consts {
        let bytes = c.ty.flash_bytes();
        total_flash_bytes = total_flash_bytes.saturating_add(bytes);
        let packing = match &c.ty {
            Type::StreamTensor {
                elem: crate::ast::ScalarType::T2,
                chunk_rows,
                ..
            } => {
                let _ = chunk_rows;
                "I2_S Flash-streamed (4 weights/byte)"
            }
            Type::Tensor {
                elem: crate::ast::ScalarType::T2,
                ..
            } => "I2_S (4 weights/byte)",
            Type::Tensor { .. } | Type::StreamTensor { .. } => "dense",
            Type::Hyper { .. } => "bitvector",
            _ => "scalar",
        };
        let source = match &c.value.kind {
            ExprKind::Load(p) => format!("load(\"{}\")", p),
            ExprKind::Zeros => "zeros()".to_string(),
            _ => "inline-const".to_string(),
        };
        flash_consts.push(FlashConstNode {
            name: c.name.clone(),
            ty: c.ty.clone(),
            flash_bytes: bytes,
            packing,
            source,
        });
    }

    let mut capabilities = Vec::new();
    for dev in &prog.devices {
        for m in &dev.methods {
            let params_str = m
                .params
                .iter()
                .map(|p| format!("{}: {}", p.name, p.ty))
                .collect::<Vec<_>>()
                .join(", ");
            let signature = if m.ret_type == Type::Unit {
                format!("fn {}({})", m.name, params_str)
            } else {
                format!("fn {}({}) -> {}", m.name, params_str, m.ret_type)
            };
            let used = checked
                .used_capabilities
                .contains(&(dev.name.clone(), m.name.clone()));
            capabilities.push(CapabilityNode {
                device: dev.name.clone(),
                method: m.name.clone(),
                signature,
                used,
            });
        }
    }

    let mut functions = Vec::new();
    for f in &prog.functions {
        let params = f
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, p.ty))
            .collect::<Vec<_>>();
        let callees = checked.call_graph.get(&f.name).cloned().unwrap_or_default();
        let dev_calls = checked
            .device_calls
            .get(&f.name)
            .map(|pairs| {
                pairs
                    .iter()
                    .map(|(d, m)| format!("{}.{}", d, m))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        functions.push(CallGraphNode {
            name: f.name.clone(),
            params,
            ret_type: f.ret_type.to_string(),
            callees,
            device_calls: dev_calls,
        });
    }

    SystemGraph {
        budget_bytes: prog.budget.bytes,
        budget_display,
        flash_consts,
        total_flash_bytes,
        capabilities,
        functions,
        call_order: checked.topo_order.clone(),
        acyclic: true,
    }
}

impl SystemGraph {
    pub fn pretty_print(&self) -> String {
        let mut out = String::new();
        out.push_str("=== LEVEL 1: SYSTEM GRAPH ===\n");
        out.push_str(&format!(
            "trust_boundary.ram_budget : {} ({} B)\n",
            self.budget_display, self.budget_bytes
        ));
        out.push_str(&format!(
            "trust_boundary.flash_rom  : {} B ({} const(s))\n",
            self.total_flash_bytes,
            self.flash_consts.len()
        ));
        out.push_str(&format!(
            "call_dag.acyclic          : {}\n",
            if self.acyclic { "verified" } else { "cycle" }
        ));
        out.push_str(&format!(
            "call_dag.topo_order       : [{}]\n",
            self.call_order.join(", ")
        ));

        out.push_str("\n[flash_constants]\n");
        if self.flash_consts.is_empty() {
            out.push_str("  (none)\n");
        } else {
            for c in &self.flash_consts {
                out.push_str(&format!(
                    "  const {}: {} | {} B flash | {} | {}\n",
                    c.name, c.ty, c.flash_bytes, c.packing, c.source
                ));
            }
        }

        out.push_str("\n[device_capabilities]\n");
        if self.capabilities.is_empty() {
            out.push_str("  (none, pure compute sandbox)\n");
        } else {
            for cap in &self.capabilities {
                let status = if cap.used { "used" } else { "declared-unused" };
                out.push_str(&format!(
                    "  {}.{} : {} [{}]\n",
                    cap.device, cap.method, cap.signature, status
                ));
            }
        }

        out.push_str("\n[call_dag]\n");
        for f in &self.functions {
            out.push_str(&format!(
                "  fn {}({}) -> {} | calls=[{}] | devices=[{}]\n",
                f.name,
                f.params.join(", "),
                f.ret_type,
                f.callees.join(", "),
                f.device_calls.join(", ")
            ));
        }

        out
    }
}
