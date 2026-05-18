use std::fmt::Write;

use super::{MachineFunction, MachineOperand, MachineReg};

pub fn dump_machine_function(function: &MachineFunction) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "machine fn {} {{", function.name);
    for (id, vreg) in function.vregs.iter() {
        let name = vreg.name.as_deref().unwrap_or("");
        let _ = writeln!(out, "  %{}: {:?} {}", id.raw(), vreg.class, name);
    }
    for (id, object) in function.frame_objects.iter() {
        let name = object.name.as_deref().unwrap_or("");
        let _ = writeln!(
            out,
            "  fi#{}: bytes={}, align={} {}",
            id.raw(),
            object.bytes,
            object.align,
            name
        );
    }
    for (block_id, block) in function.blocks.iter() {
        let label = block
            .label
            .as_deref()
            .map(str::to_string)
            .unwrap_or_else(|| format!("bb{}", block_id.raw()));
        let _ = writeln!(out, "{}:", label);
        for inst in &block.insts {
            let _ = write!(out, "    {}", inst.opcode.mnemonic());
            if !inst.operands.is_empty() {
                let operands = inst
                    .operands
                    .iter()
                    .map(format_operand)
                    .collect::<Vec<_>>()
                    .join(", ");
                let _ = write!(out, " {operands}");
            }
            if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
                let uses = inst
                    .implicit_uses
                    .iter()
                    .map(|reg| reg.name())
                    .collect::<Vec<_>>()
                    .join(",");
                let defs = inst
                    .implicit_defs
                    .iter()
                    .map(|reg| reg.name())
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = write!(out, " ; implicit use=[{uses}] def=[{defs}]");
            }
            let _ = writeln!(out);
        }
    }
    let _ = writeln!(out, "}}");
    out
}

fn format_operand(operand: &MachineOperand) -> String {
    match operand {
        MachineOperand::Reg(reg) => format_reg(*reg),
        MachineOperand::Imm(value) => value.to_string(),
        MachineOperand::Block(block) => format!("bb{}", block.raw()),
        MachineOperand::FrameIndex(frame) => format!("fi#{}", frame.raw()),
        MachineOperand::Symbol(symbol) => format!("sym#{}", symbol.raw()),
        MachineOperand::Label(label) => label.clone(),
    }
}

fn format_reg(reg: MachineReg) -> String {
    match reg {
        MachineReg::Phys(reg) => reg.name().to_string(),
        MachineReg::Virt(reg) => format!("%{}", reg.raw()),
    }
}
