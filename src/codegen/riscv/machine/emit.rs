use std::collections::BTreeSet;

use crate::codegen::riscv::asm::{
    emit_addi_or_li_add, emit_adjust_sp, emit_load_double, emit_load_float, emit_load_reg,
    emit_load_word, emit_store_double, emit_store_float, emit_store_reg, emit_store_word,
};
use crate::error::CompileError;
use crate::hir::symbol::SymbolTable;

use super::frame::layout_machine_frame;
use super::target::{RA, S0, SP, ZERO};
use super::{
    MachineBlockId, MachineFrameLayout, MachineFunction, MachineInst, MachineOpcode,
    MachineOperand, MachineReg, PhysReg, PseudoOpcode, RegClass, RvOpcode, is_callee_saved,
};

pub fn emit_machine_function(
    function: &MachineFunction,
    symbols: &SymbolTable,
) -> Result<Vec<String>, CompileError> {
    let mut out = Vec::new();
    let saved_regs = used_callee_saved_regs(function);
    let frame = layout_machine_frame(function, &saved_regs);
    out.push(format!("\t.globl {}", function.name));
    out.push(format!("\t.type {}, @function", function.name));
    out.push(format!("{}:", function.name));
    emit_adjust_sp(&mut out, -frame.frame_size);
    emit_store_reg(&mut out, "ra", "sp", frame.frame_size - 8, "t6");
    emit_store_reg(&mut out, "s0", "sp", frame.frame_size - 16, "t6");
    emit_addi_or_li_add(&mut out, "s0", "sp", frame.frame_size, "t6");
    for (reg, offset) in &frame.saved_int_offsets {
        emit_store_reg(&mut out, reg.name(), "s0", *offset, "t6");
    }
    for (reg, offset) in &frame.saved_float_offsets {
        emit_store_double(&mut out, reg.name(), "s0", *offset, "t6");
    }

    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let Some(block) = function.blocks.get(block_id) else {
            return Err(CompileError::new("internal error: missing machine block"));
        };
        out.push(format!("{}:", block_label(&function.name, block_id)));
        for inst in &block.insts {
            emit_inst(function, symbols, &frame, inst, &mut out)?;
        }
    }

    out.push(format!(".L_{}_epilogue:", function.name));
    for (reg, offset) in &frame.saved_float_offsets {
        emit_load_double(&mut out, reg.name(), "s0", *offset, "t6");
    }
    for (reg, offset) in &frame.saved_int_offsets {
        emit_load_reg(&mut out, reg.name(), "s0", *offset, "t6");
    }
    emit_load_reg(&mut out, "ra", "s0", -8, "t6");
    emit_load_reg(&mut out, "s0", "s0", -16, "t6");
    emit_adjust_sp(&mut out, frame.frame_size);
    out.push("\tret".to_string());
    out.push(format!("\t.size {}, .-{}", function.name, function.name));
    Ok(out)
}

fn emit_inst(
    function: &MachineFunction,
    symbols: &SymbolTable,
    frame: &MachineFrameLayout,
    inst: &MachineInst,
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    match inst.opcode {
        MachineOpcode::Rv(opcode) => emit_rv_inst(function, frame, opcode, &inst.operands, out),
        MachineOpcode::Pseudo(opcode) => emit_pseudo(function, symbols, frame, opcode, inst, out),
    }
}

fn emit_pseudo(
    function: &MachineFunction,
    symbols: &SymbolTable,
    frame: &MachineFrameLayout,
    opcode: PseudoOpcode,
    inst: &MachineInst,
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    match opcode {
        PseudoOpcode::Copy => {
            let dst = reg_name(&inst.operands[0])?;
            let src = reg_name(&inst.operands[1])?;
            emit_move(out, dst, src, reg_class(&inst.operands[0])?);
            Ok(())
        }
        PseudoOpcode::LoadImm => {
            out.push(format!(
                "\tli {}, {}",
                reg_name(&inst.operands[0])?,
                imm_value(&inst.operands[1])?
            ));
            Ok(())
        }
        PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress => {
            let dst = reg_name(&inst.operands[0])?;
            match &inst.operands[1] {
                MachineOperand::Symbol(symbol) => {
                    let name = symbols
                        .get(*symbol)
                        .map(|symbol| symbol.name.as_str())
                        .ok_or_else(|| CompileError::new("internal error: invalid symbol"))?;
                    out.push(format!("\tla {dst}, {name}"));
                    Ok(())
                }
                MachineOperand::FrameIndex(frame_index) => {
                    let offset = frame.frame_offset(*frame_index).ok_or_else(|| {
                        CompileError::new("internal error: missing frame object offset")
                    })?;
                    emit_addi_or_li_add(out, dst, "s0", offset, "t6");
                    Ok(())
                }
                _ => Err(CompileError::new("internal error: bad address pseudo")),
            }
        }
        PseudoOpcode::SpillLoad => {
            let dst = reg_name(&inst.operands[0])?;
            let frame_index = frame_index(&inst.operands[1])?;
            let object = function
                .frame_objects
                .get(frame_index)
                .ok_or_else(|| CompileError::new("internal error: invalid spill frame object"))?;
            let offset = frame.frame_offset(frame_index).ok_or_else(|| {
                CompileError::new("internal error: missing spill frame object offset")
            })?;
            match reg_class(&inst.operands[0])? {
                RegClass::Int if object.bytes <= 4 => emit_load_word(out, dst, "s0", offset, "t6"),
                RegClass::Int => emit_load_reg(out, dst, "s0", offset, "t6"),
                RegClass::Float => emit_load_float(out, dst, "s0", offset, "t6"),
            }
            Ok(())
        }
        PseudoOpcode::SpillStore => {
            let src = reg_name(&inst.operands[0])?;
            let frame_index = frame_index(&inst.operands[1])?;
            let object = function
                .frame_objects
                .get(frame_index)
                .ok_or_else(|| CompileError::new("internal error: invalid spill frame object"))?;
            let offset = frame.frame_offset(frame_index).ok_or_else(|| {
                CompileError::new("internal error: missing spill frame object offset")
            })?;
            match reg_class(&inst.operands[0])? {
                RegClass::Int if object.bytes <= 4 => emit_store_word(out, src, "s0", offset, "t6"),
                RegClass::Int => emit_store_reg(out, src, "s0", offset, "t6"),
                RegClass::Float => emit_store_float(out, src, "s0", offset, "t6"),
            }
            Ok(())
        }
        PseudoOpcode::Call => {
            let symbol = symbol_operand(&inst.operands[0])?;
            let name = symbols
                .get(symbol)
                .map(|symbol| runtime_name(&symbol.name).to_string())
                .ok_or_else(|| CompileError::new("internal error: invalid call symbol"))?;
            out.push(format!("\tcall {name}"));
            Ok(())
        }
        PseudoOpcode::Return => {
            out.push(format!("\tj .L_{}_epilogue", function.name));
            Ok(())
        }
        PseudoOpcode::ParallelCopy => emit_parallel_copy(&inst.operands, out),
    }
}

fn emit_rv_inst(
    function: &MachineFunction,
    frame: &MachineFrameLayout,
    opcode: RvOpcode,
    operands: &[MachineOperand],
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    match opcode {
        RvOpcode::Lw | RvOpcode::Ld | RvOpcode::Flw => {
            let dst = reg_name(&operands[0])?;
            let base = reg_name(&operands[1])?;
            let offset = load_store_offset(frame, &operands[2])?;
            match opcode {
                RvOpcode::Lw => emit_load_word(out, dst, base, offset, "t6"),
                RvOpcode::Ld => emit_load_reg(out, dst, base, offset, "t6"),
                RvOpcode::Flw => emit_load_float(out, dst, base, offset, "t6"),
                _ => unreachable!(),
            }
        }
        RvOpcode::Sw | RvOpcode::Sd | RvOpcode::Fsw => {
            let src = reg_name(&operands[0])?;
            let base = reg_name(&operands[1])?;
            let offset = load_store_offset(frame, &operands[2])?;
            match opcode {
                RvOpcode::Sw => emit_store_word(out, src, base, offset, "t6"),
                RvOpcode::Sd => emit_store_reg(out, src, base, offset, "t6"),
                RvOpcode::Fsw => emit_store_float(out, src, base, offset, "t6"),
                _ => unreachable!(),
            }
        }
        RvOpcode::FcvtWS => {
            let dst = reg_name(&operands[0])?;
            let src = reg_name(&operands[1])?;
            out.push(format!("\tfcvt.w.s {dst}, {src}, rtz"));
        }
        RvOpcode::Jal => {
            let rd = reg_name(&operands[0])?;
            let target = block_operand(&operands[1])?;
            out.push(format!(
                "\tjal {rd}, {}",
                block_label(&function.name, target)
            ));
        }
        RvOpcode::CJ => {
            let target = block_operand(&operands[0])?;
            out.push(format!("\tc.j {}", block_label(&function.name, target)));
        }
        RvOpcode::CBeqz | RvOpcode::CBnez => {
            let src = reg_name(&operands[0])?;
            let target = block_operand(&operands[1])?;
            out.push(format!(
                "\t{} {src}, {}",
                opcode.mnemonic(),
                block_label(&function.name, target)
            ));
        }
        RvOpcode::CMv | RvOpcode::CAdd => {
            let dst = reg_name(&operands[0])?;
            let src = reg_name(&operands[1])?;
            out.push(format!("\t{} {dst}, {src}", opcode.mnemonic()));
        }
        RvOpcode::CAddi | RvOpcode::CAddiw | RvOpcode::CLi => {
            let dst = reg_name(&operands[0])?;
            let value = imm_value(&operands[1])?;
            out.push(format!("\t{} {dst}, {value}", opcode.mnemonic()));
        }
        RvOpcode::CLw | RvOpcode::CLd | RvOpcode::CLwsp | RvOpcode::CLdsp => {
            let dst = reg_name(&operands[0])?;
            let base = reg_name(&operands[1])?;
            let offset = imm_value(&operands[2])?;
            out.push(format!("\t{} {dst}, {offset}({base})", opcode.mnemonic()));
        }
        RvOpcode::CSw | RvOpcode::CSd | RvOpcode::CSwsp | RvOpcode::CSdsp => {
            let src = reg_name(&operands[0])?;
            let base = reg_name(&operands[1])?;
            let offset = imm_value(&operands[2])?;
            out.push(format!("\t{} {src}, {offset}({base})", opcode.mnemonic()));
        }
        RvOpcode::Beq | RvOpcode::Bne | RvOpcode::Blt | RvOpcode::Bge => {
            let lhs = reg_name(&operands[0])?;
            let rhs = reg_name(&operands[1])?;
            let target = block_operand(&operands[2])?;
            out.push(format!(
                "\t{} {lhs}, {rhs}, {}",
                opcode.mnemonic(),
                block_label(&function.name, target)
            ));
        }
        _ if opcode.profile().may_emit_as_three_operand() => {
            let args = operands
                .iter()
                .map(format_operand)
                .collect::<Result<Vec<_>, _>>()?
                .join(", ");
            out.push(format!("\t{} {args}", opcode.mnemonic()));
        }
        _ => {
            let args = operands
                .iter()
                .map(format_operand)
                .collect::<Result<Vec<_>, _>>()?
                .join(", ");
            if args.is_empty() {
                out.push(format!("\t{}", opcode.mnemonic()));
            } else {
                out.push(format!("\t{} {args}", opcode.mnemonic()));
            }
        }
    }
    Ok(())
}

trait OperandProfileExt {
    fn may_emit_as_three_operand(self) -> bool;
}

impl OperandProfileExt for super::OperandProfile {
    fn may_emit_as_three_operand(self) -> bool {
        !matches!(
            self,
            super::OperandProfile::None
                | super::OperandProfile::Fence
                | super::OperandProfile::Compressed(_)
        )
    }
}

fn used_callee_saved_regs(function: &MachineFunction) -> Vec<PhysReg> {
    let mut regs = Vec::new();
    let mut seen = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in &inst.operands {
                let MachineOperand::Reg(MachineReg::Phys(reg)) = operand else {
                    continue;
                };
                if is_callee_saved(*reg) && seen.insert(reg.name()) {
                    regs.push(*reg);
                }
            }
        }
    }
    regs
}

fn format_operand(operand: &MachineOperand) -> Result<String, CompileError> {
    match operand {
        MachineOperand::Reg(reg) => Ok(match reg {
            MachineReg::Phys(reg) => reg.name().to_string(),
            MachineReg::Virt(_) => {
                return Err(CompileError::new(
                    "internal error: virtual register reached machine emitter",
                ));
            }
        }),
        MachineOperand::Imm(value) => Ok(value.to_string()),
        MachineOperand::Block(_) => Err(CompileError::new(
            "internal error: block operand needs branch formatting",
        )),
        MachineOperand::FrameIndex(frame) => Ok(format!("fi#{}", frame.raw())),
        MachineOperand::Symbol(symbol) => Ok(format!("sym#{}", symbol.raw())),
        MachineOperand::Label(label) => Ok(label.clone()),
    }
}

fn reg_name(operand: &MachineOperand) -> Result<&'static str, CompileError> {
    match operand {
        MachineOperand::Reg(MachineReg::Phys(reg)) => Ok(reg.name()),
        MachineOperand::Reg(MachineReg::Virt(_)) => Err(CompileError::new(
            "internal error: virtual register reached machine emitter",
        )),
        _ => Err(CompileError::new(
            "internal error: expected register operand",
        )),
    }
}

fn reg_class(operand: &MachineOperand) -> Result<RegClass, CompileError> {
    match operand {
        MachineOperand::Reg(MachineReg::Phys(reg)) => Ok(reg.class()),
        MachineOperand::Reg(MachineReg::Virt(_)) => Err(CompileError::new(
            "internal error: virtual register reached machine emitter",
        )),
        _ => Err(CompileError::new(
            "internal error: expected register operand",
        )),
    }
}

fn imm_value(operand: &MachineOperand) -> Result<i64, CompileError> {
    match operand {
        MachineOperand::Imm(value) => Ok(*value),
        _ => Err(CompileError::new(
            "internal error: expected immediate operand",
        )),
    }
}

fn load_store_offset(
    frame: &MachineFrameLayout,
    operand: &MachineOperand,
) -> Result<i64, CompileError> {
    match operand {
        MachineOperand::Imm(value) => Ok(*value),
        MachineOperand::FrameIndex(frame_index) => {
            frame.frame_offset(*frame_index).ok_or_else(|| {
                CompileError::new("internal error: missing frame object offset for load/store")
            })
        }
        _ => Err(CompileError::new(
            "internal error: expected immediate or frame index offset",
        )),
    }
}

fn block_operand(operand: &MachineOperand) -> Result<MachineBlockId, CompileError> {
    match operand {
        MachineOperand::Block(block) => Ok(*block),
        _ => Err(CompileError::new("internal error: expected block operand")),
    }
}

fn frame_index(operand: &MachineOperand) -> Result<super::MachineFrameObjectId, CompileError> {
    match operand {
        MachineOperand::FrameIndex(frame) => Ok(*frame),
        _ => Err(CompileError::new(
            "internal error: expected frame index operand",
        )),
    }
}

fn symbol_operand(operand: &MachineOperand) -> Result<crate::hir::symbol::SymbolId, CompileError> {
    match operand {
        MachineOperand::Symbol(symbol) => Ok(*symbol),
        _ => Err(CompileError::new("internal error: expected symbol operand")),
    }
}

fn emit_move(out: &mut Vec<String>, dst: &str, src: &str, class: RegClass) {
    if dst == src {
        return;
    }
    match class {
        RegClass::Int => out.push(format!("\tmv {dst}, {src}")),
        RegClass::Float => out.push(format!("\tfsgnj.s {dst}, {src}, {src}")),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CopyPair {
    dst: String,
    src: String,
    class: RegClass,
}

fn emit_parallel_copy(
    operands: &[MachineOperand],
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    let mut pending = Vec::new();
    for pair in operands.chunks(2) {
        let [dst, src] = pair else {
            continue;
        };
        let dst_name = reg_name(dst)?.to_string();
        let src_name = reg_name(src)?.to_string();
        if dst_name != src_name {
            pending.push(CopyPair {
                dst: dst_name,
                src: src_name,
                class: reg_class(dst)?,
            });
        }
    }
    while !pending.is_empty() {
        if let Some(index) = pending
            .iter()
            .position(|copy| !pending.iter().any(|other| other.src == copy.dst))
        {
            let copy = pending.remove(index);
            emit_move(out, &copy.dst, &copy.src, copy.class);
            continue;
        }

        let copy = pending[0].clone();
        let scratch = parallel_copy_scratch(copy.class);
        emit_move(out, scratch, &copy.src, copy.class);
        for pending_copy in &mut pending {
            if pending_copy.src == copy.src {
                pending_copy.src = scratch.to_string();
            }
        }
    }
    Ok(())
}

fn parallel_copy_scratch(class: RegClass) -> &'static str {
    match class {
        RegClass::Int => "t6",
        RegClass::Float => "ft11",
    }
}

pub fn block_label(function_name: &str, block: MachineBlockId) -> String {
    format!(".L_{}_bb{}", function_name, block.raw())
}

fn runtime_name(name: &str) -> &str {
    match name {
        "starttime" => "_sysy_starttime",
        "stoptime" => "_sysy_stoptime",
        _ => name,
    }
}

pub fn hard_zero() -> MachineOperand {
    MachineOperand::reg(MachineReg::phys(ZERO))
}

pub fn hard_sp() -> MachineOperand {
    MachineOperand::reg(MachineReg::phys(SP))
}

pub fn hard_s0() -> MachineOperand {
    MachineOperand::reg(MachineReg::phys(S0))
}

pub fn hard_ra() -> MachineOperand {
    MachineOperand::reg(MachineReg::phys(RA))
}
