pub mod comp_ir;
pub mod machine_ir;
pub mod system_graph;

use crate::arena::{optimize_arena, ArenaReport};
use crate::sema::CheckedProgram;

use self::comp_ir::{lower_comp_ir, CompModule};
use self::machine_ir::{lower_machine_ir, MachineModule};
use self::system_graph::{lower_system_graph, SystemGraph};

#[derive(Debug, Clone)]
pub struct IrPipeline {
    pub system_graph: SystemGraph,
    pub comp_ir: CompModule,
    pub machine_ir: MachineModule,
    pub arena: ArenaReport,
}

pub fn lower_to_ir(checked: &CheckedProgram) -> IrPipeline {
    let system_graph = lower_system_graph(checked);
    let comp_ir = lower_comp_ir(checked);
    let machine_ir = lower_machine_ir(&comp_ir);
    let arena = optimize_arena(&comp_ir);
    IrPipeline {
        system_graph,
        comp_ir,
        machine_ir,
        arena,
    }
}

impl IrPipeline {
    pub fn pretty_print(&self) -> String {
        let mut out = String::new();
        out.push_str(&self.system_graph.pretty_print());
        out.push('\n');
        out.push_str(&self.comp_ir.pretty_print());
        out.push('\n');
        out.push_str(&self.machine_ir.pretty_print());
        out.push('\n');
        out.push_str(&self.arena.pretty_print());
        out
    }
}
