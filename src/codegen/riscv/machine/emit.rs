use std::collections::BTreeMap;

use crate::codegen::riscv::asm::{
    emit_addi_or_li_add, emit_adjust_sp, emit_load_double, emit_load_float, emit_load_mnemonic,
    emit_load_reg, emit_load_word, emit_store_double, emit_store_float, emit_store_mnemonic,
    emit_store_reg, emit_store_word,
};
use crate::error::CompileError;
use crate::hir::symbol::SymbolTable;

pub(crate) use super::frame::used_callee_saved_regs;
use super::frame::{layout_machine_frame, plan_machine_frame};
use super::opcode::OperandProfile;
use super::regalloc::{MachineBlockFrequency, estimate_machine_block_frequency};
use super::target::{S0, T6, ZERO};
use super::{
    MachineBlockId, MachineFrameLayout, MachineFramePlan, MachineFunction, MachineInst,
    MachineOpcode, MachineOperand, MachineReg, MachineRegBank, PseudoOpcode, RegClass, RvOpcode,
};

const CONDITIONAL_BRANCH_SAFE_BYTES: u64 = 3500;
const JAL_SAFE_BYTES: u64 = 900_000;
const LONG_BRANCH_BYTES: u64 = 16;
const LONG_JUMP_BYTES: u64 = 16;
// A large-offset save can require an eight-instruction `li`, one address add,
// and the store itself. Use the true 40-byte per-operation upper bound when a
// relocated prologue participates in branch-range planning.
const FRAME_SEQUENCE_OP_BYTES: u64 = 40;

pub fn emit_machine_function(
    function: &MachineFunction,
    symbols: &SymbolTable,
) -> Result<Vec<String>, CompileError> {
    let mut out = Vec::new();
    let saved_regs = used_callee_saved_regs(function);
    let frame = layout_machine_frame(function, &saved_regs);
    let has_calls = function_has_calls(function);
    let needs_frame = has_calls
        || !function.frame_objects.is_empty()
        || !saved_regs.is_empty()
        || function.max_outgoing_arg_bytes > 0
        || function_uses_frame_pointer(function);
    let frame_plan = if needs_frame {
        plan_machine_frame(function)
    } else {
        MachineFramePlan::Entry
    };
    out.push(format!("\t.globl {}", function.name));
    out.push(format!("\t.type {}, @function", function.name));
    out.push(format!("{}:", function.name));
    if needs_frame && matches!(frame_plan, MachineFramePlan::Entry) {
        emit_frame_prologue(&mut out, &frame, has_calls);
    }

    let block_ids = layout_machine_blocks(function);
    let branch_ranges = BranchRangePlan::new(
        function,
        &block_ids,
        frame_plan.prologue_block(),
        frame_prologue_size_upper_bound(&frame, has_calls),
    );
    let mut long_branch_counter = 0usize;
    for (layout_index, block_id) in block_ids.iter().copied().enumerate() {
        let Some(block) = function.blocks.get(block_id) else {
            return Err(CompileError::new("internal error: missing machine block"));
        };
        let fallthrough = block_ids.get(layout_index + 1).copied();
        let tail = fallthrough.and_then(|next| fallthrough_tail(block, next));
        let return_falls_through = fallthrough.is_none()
            && !frame_plan.return_is_unframed(block_id)
            && block
                .insts
                .last()
                .is_some_and(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Return));
        out.push(format!("{}:", block_label(&function.name, block_id)));
        if frame_plan.prologue_block() == Some(block_id) {
            emit_frame_prologue(&mut out, &frame, has_calls);
        }
        for (inst_index, inst) in block.insts.iter().enumerate() {
            if tail
                .as_ref()
                .is_some_and(|tail| tail.omitted_jump == inst_index)
                || return_falls_through && inst_index + 1 == block.insts.len()
            {
                continue;
            }
            let inst = tail
                .as_ref()
                .and_then(|tail| {
                    tail.rewritten_branch
                        .as_ref()
                        .and_then(|(index, branch)| (*index == inst_index).then_some(branch))
                })
                .unwrap_or(inst);
            emit_inst(
                function,
                symbols,
                &frame,
                &branch_ranges,
                block_id,
                inst_index,
                &mut long_branch_counter,
                frame_plan.return_is_unframed(block_id),
                inst,
                &mut out,
            )?;
        }
    }

    out.push(format!(".L_{}_epilogue:", function.name));
    if needs_frame {
        emit_frame_epilogue(&mut out, &frame, has_calls);
    }
    out.push("\tret".to_string());
    out.push(format!("\t.size {}, .-{}", function.name, function.name));
    Ok(out)
}

struct FallthroughTail {
    omitted_jump: usize,
    rewritten_branch: Option<(usize, MachineInst)>,
}

// PERF: Block placement deliberately makes a hot successor adjacent. Resolving
// that relation here removes the corresponding `jal`, and inverts a two-way
// tail when the conditional edge is the selected fallthrough.
fn fallthrough_tail(
    block: &super::MachineBlock,
    next_block: MachineBlockId,
) -> Option<FallthroughTail> {
    let jump_index = block.insts.len().checked_sub(1)?;
    let jump_target = unconditional_jump_target(block.insts.get(jump_index)?)?;
    if jump_target == next_block {
        return Some(FallthroughTail {
            omitted_jump: jump_index,
            rewritten_branch: None,
        });
    }

    let branch_index = jump_index.checked_sub(1)?;
    let branch = block.insts.get(branch_index)?;
    if conditional_branch_target(branch) != Some(next_block) {
        return None;
    }
    let MachineOpcode::Rv(opcode) = branch.opcode else {
        return None;
    };
    let mut rewritten = branch.clone();
    rewritten.opcode = MachineOpcode::Rv(invert_branch_opcode(opcode).ok()?);
    let target = rewritten
        .operands
        .iter_mut()
        .find(|operand| matches!(operand, MachineOperand::Block(_)))?;
    *target = MachineOperand::Block(jump_target);
    Some(FallthroughTail {
        omitted_jump: jump_index,
        rewritten_branch: Some((branch_index, rewritten)),
    })
}

fn emit_frame_prologue(out: &mut Vec<String>, frame: &MachineFrameLayout, has_calls: bool) {
    emit_adjust_sp(out, -frame.frame_size);
    if has_calls {
        emit_store_reg(out, "ra", "sp", frame.frame_size - 8, "t6");
    }
    emit_store_reg(out, "s0", "sp", frame.frame_size - 16, "t6");
    emit_addi_or_li_add(out, "s0", "sp", frame.frame_size, "t6");
    for (reg, offset) in &frame.saved_int_offsets {
        emit_store_reg(out, reg.name(), "s0", *offset, "t6");
    }
    for (reg, offset) in &frame.saved_float_offsets {
        emit_store_double(out, reg.name(), "s0", *offset, "t6");
    }
}

fn emit_frame_epilogue(out: &mut Vec<String>, frame: &MachineFrameLayout, has_calls: bool) {
    for (reg, offset) in &frame.saved_float_offsets {
        emit_load_double(out, reg.name(), "s0", *offset, "t6");
    }
    for (reg, offset) in &frame.saved_int_offsets {
        emit_load_reg(out, reg.name(), "s0", *offset, "t6");
    }
    if has_calls {
        emit_load_reg(out, "ra", "s0", -8, "t6");
    }
    emit_load_reg(out, "s0", "s0", -16, "t6");
    emit_adjust_sp(out, frame.frame_size);
}

fn frame_prologue_size_upper_bound(frame: &MachineFrameLayout, has_calls: bool) -> u64 {
    let operations = 3usize
        + usize::from(has_calls)
        + frame.saved_int_offsets.len()
        + frame.saved_float_offsets.len();
    operations as u64 * FRAME_SEQUENCE_OP_BYTES
}

fn layout_machine_blocks(function: &MachineFunction) -> Vec<MachineBlockId> {
    let mut out = Vec::with_capacity(function.blocks.len());
    let mut seen = vec![false; function.blocks.len()];
    let mut next = Some(function.entry);
    let frequency = estimate_machine_block_frequency(function);

    while out.len() < function.blocks.len() {
        let Some(start) = next
            .filter(|block| block_is_unseen(*block, &seen))
            .or_else(|| first_unseen_block(function, &seen))
        else {
            break;
        };

        let mut current = start;
        loop {
            let raw = current.raw() as usize;
            if raw >= seen.len() || seen[raw] {
                break;
            }
            seen[raw] = true;
            out.push(current);

            let Some(block) = function.blocks.get(current) else {
                break;
            };
            let Some(fallthrough) = preferred_fallthrough_successor(block, &seen, &frequency)
            else {
                break;
            };
            current = fallthrough;
        }
        next = None;
    }

    out
}

fn first_unseen_block(function: &MachineFunction, seen: &[bool]) -> Option<MachineBlockId> {
    function
        .blocks
        .ids()
        .find(|block| block_is_unseen(*block, seen))
}

fn function_uses_frame_pointer(function: &MachineFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.insts.iter().any(|inst| {
            inst.operands
                .iter()
                .any(|operand| matches!(operand, MachineOperand::Reg(MachineReg::Phys(reg)) if *reg == S0))
                || inst.implicit_uses.contains(&S0)
                || inst.implicit_defs.contains(&S0)
        })
    })
}

fn block_is_unseen(block: MachineBlockId, seen: &[bool]) -> bool {
    seen.get(block.raw() as usize).is_some_and(|seen| !*seen)
}

fn preferred_fallthrough_successor(
    block: &super::MachineBlock,
    seen: &[bool],
    frequency: &MachineBlockFrequency,
) -> Option<MachineBlockId> {
    let jump = block
        .insts
        .last()
        .and_then(unconditional_jump_target)
        .filter(|target| block_is_unseen(*target, seen));
    let branch = block
        .insts
        .iter()
        .rev()
        .skip(1)
        .find_map(conditional_branch_target)
        .filter(|target| block_is_unseen(*target, seen));

    match (jump, branch) {
        (Some(jump), Some(branch))
            if frequency.block_weight(branch) > frequency.block_weight(jump) =>
        {
            // PERF: When both arms can be placed next, keep the successor in
            // the deeper natural loop contiguous with its predecessor. The
            // assembly cleanup inverts the condition and removes the explicit
            // jump, so this improves the estimated hot fallthrough without
            // adding a branch or changing CFG semantics. Equal weights retain
            // the established false-edge order for deterministic output.
            Some(branch)
        }
        (Some(jump), _) => Some(jump),
        (None, branch) => branch,
    }
}

fn unconditional_jump_target(inst: &MachineInst) -> Option<MachineBlockId> {
    match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Jal) => match inst.operands.as_slice() {
            [
                MachineOperand::Reg(MachineReg::Phys(reg)),
                MachineOperand::Block(target),
            ] if *reg == ZERO => Some(*target),
            _ => None,
        },
        _ => None,
    }
}

fn conditional_branch_target(inst: &MachineInst) -> Option<MachineBlockId> {
    match inst.opcode {
        MachineOpcode::Rv(opcode) if opcode.is_branch() => {
            inst.operands.iter().find_map(|operand| {
                let MachineOperand::Block(target) = operand else {
                    return None;
                };
                Some(*target)
            })
        }
        _ => None,
    }
}

fn emit_inst(
    function: &MachineFunction,
    symbols: &SymbolTable,
    frame: &MachineFrameLayout,
    branch_ranges: &BranchRangePlan,
    block_id: MachineBlockId,
    inst_index: usize,
    long_branch_counter: &mut usize,
    direct_return: bool,
    inst: &MachineInst,
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    match inst.opcode {
        MachineOpcode::Rv(opcode) => emit_rv_inst(
            function,
            frame,
            branch_ranges,
            block_id,
            inst_index,
            long_branch_counter,
            opcode,
            &inst.operands,
            out,
        ),
        MachineOpcode::Pseudo(opcode) => emit_pseudo(
            function,
            symbols,
            frame,
            branch_ranges,
            block_id,
            inst_index,
            long_branch_counter,
            direct_return,
            opcode,
            inst,
            out,
        ),
    }
}

fn emit_pseudo(
    function: &MachineFunction,
    symbols: &SymbolTable,
    frame: &MachineFrameLayout,
    branch_ranges: &BranchRangePlan,
    block_id: MachineBlockId,
    inst_index: usize,
    long_branch_counter: &mut usize,
    direct_return: bool,
    opcode: PseudoOpcode,
    inst: &MachineInst,
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    match opcode {
        PseudoOpcode::Copy => {
            let dst = reg_name(&inst.operands[0])?;
            let src = reg_name(&inst.operands[1])?;
            emit_move(
                out,
                dst,
                src,
                reg_class(&inst.operands[0])?,
                reg_bank(&inst.operands[0])?,
                inst.copy_widths.first().copied().unwrap_or(32),
            );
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
                MachineOperand::Label(label) if matches!(opcode, PseudoOpcode::LoadAddress) => {
                    // PERF: Compiler-owned global aliases are local and
                    // non-preemptible. `lla` therefore uses PC-relative
                    // arithmetic instead of the PIE `la` GOT load.
                    out.push(format!("\tlla {dst}, {label}"));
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
            if reg_bank(&inst.operands[0])? != MachineRegBank::Scalar {
                return Err(CompileError::new(
                    "internal error: vector and mask registers are non-spillable",
                ));
            }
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
                RegClass::Float if object.bytes <= 4 => {
                    emit_load_float(out, dst, "s0", offset, "t6")
                }
                RegClass::Float => emit_load_double(out, dst, "s0", offset, "t6"),
            }
            Ok(())
        }
        PseudoOpcode::SpillStore => {
            if reg_bank(&inst.operands[0])? != MachineRegBank::Scalar {
                return Err(CompileError::new(
                    "internal error: vector and mask registers are non-spillable",
                ));
            }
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
                RegClass::Float if object.bytes <= 4 => {
                    emit_store_float(out, src, "s0", offset, "t6")
                }
                RegClass::Float => emit_store_double(out, src, "s0", offset, "t6"),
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
            if direct_return {
                out.push("\tret".to_string());
                return Ok(());
            }
            let target = format!(".L_{}_epilogue", function.name);
            if branch_ranges.needs_long_jump_to_epilogue(block_id, inst_index) {
                emit_long_jump(out, &target);
            } else {
                out.push(format!("\tj {target}"));
            }
            Ok(())
        }
        PseudoOpcode::JumpTable => emit_jump_table(
            function,
            branch_ranges,
            block_id,
            inst_index,
            long_branch_counter,
            inst,
            out,
        ),
        PseudoOpcode::ParallelCopy => emit_parallel_copy(&inst.operands, &inst.copy_widths, out),
    }
}

fn emit_jump_table(
    function: &MachineFunction,
    branch_ranges: &BranchRangePlan,
    block_id: MachineBlockId,
    inst_index: usize,
    long_branch_counter: &mut usize,
    inst: &MachineInst,
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    let discr = reg_name(&inst.operands[0])?;
    let min = imm_value(&inst.operands[1])?;
    let span = imm_value(&inst.operands[2])?;
    let default_target = block_operand(&inst.operands[3])?;
    let label = label_operand(&inst.operands[4])?;
    let slots = inst.operands[5..]
        .iter()
        .map(block_operand)
        .collect::<Result<Vec<_>, _>>()?;
    if span < 0 || span as usize != slots.len() {
        return Err(CompileError::new(
            "internal error: jump table span does not match slot count",
        ));
    }

    let delta = -min;
    if (-2048..=2047).contains(&delta) {
        out.push(format!("\taddiw t4, {discr}, {delta}"));
    } else {
        let offset_reg = if discr == "t4" { "t5" } else { "t4" };
        out.push(format!("\tli {offset_reg}, {delta}"));
        out.push(format!("\taddw t4, {discr}, {offset_reg}"));
    }
    out.push(format!("\tli t5, {span}"));
    let default_label = block_label(&function.name, default_target);
    if branch_ranges.needs_long_conditional_branch(block_id, inst_index, default_target) {
        // Jump-table bounds checks are ordinary B-type transfers. Keep them on
        // the same conservative range path as explicit Machine branches so a
        // large switch body cannot leave an out-of-range default relocation.
        emit_long_conditional_branch(
            out,
            function,
            long_branch_counter,
            RvOpcode::Bgeu,
            "t4",
            "t5",
            &default_label,
        )?;
    } else {
        out.push(format!("\tbgeu t4, t5, {default_label}"));
    }
    out.push("\tslli t4, t4, 2".to_string());
    out.push(format!("\tlla t5, {label}"));
    out.push("\tadd t4, t4, t5".to_string());
    out.push("\tlw t4, 0(t4)".to_string());
    out.push("\tadd t4, t4, t5".to_string());
    out.push("\tjalr zero, t4, 0".to_string());
    out.push("\t.section .rodata".to_string());
    out.push("\t.p2align 2".to_string());
    out.push(format!("{label}:"));
    for target in slots {
        out.push(format!(
            "\t.word {} - {label}",
            block_label(&function.name, target)
        ));
    }
    out.push("\t.text".to_string());
    Ok(())
}

fn emit_rv_inst(
    function: &MachineFunction,
    frame: &MachineFrameLayout,
    branch_ranges: &BranchRangePlan,
    block_id: MachineBlockId,
    inst_index: usize,
    long_branch_counter: &mut usize,
    opcode: RvOpcode,
    operands: &[MachineOperand],
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    if let OperandProfile::VectorUnary { .. } = opcode.profile() {
        let dst = reg_name_at(operands, 0)?;
        let src = reg_name_at(operands, 1)?;
        out.push(format!("\t{} {dst}, {src}", opcode.mnemonic()));
        return Ok(());
    }

    if let OperandProfile::VectorAlu { masked, .. } = opcode.profile() {
        let dst = reg_name_at(operands, 0)?;
        let lhs = reg_name_at(operands, 1)?;
        let rhs = reg_name_at(operands, 2)?;
        if masked {
            expect_v0_mask(operands, 3)?;
            out.push(format!("\t{} {dst}, {lhs}, {rhs}, v0.t", opcode.mnemonic()));
        } else {
            out.push(format!("\t{} {dst}, {lhs}, {rhs}", opcode.mnemonic()));
        }
        return Ok(());
    }

    match opcode {
        RvOpcode::Lb
        | RvOpcode::Lh
        | RvOpcode::Lw
        | RvOpcode::Ld
        | RvOpcode::Lbu
        | RvOpcode::Lhu
        | RvOpcode::Lwu
        | RvOpcode::Flw
        | RvOpcode::Fld => {
            let dst = reg_name(&operands[0])?;
            let base = reg_name(&operands[1])?;
            let offset = load_store_offset(frame, &operands[2])?;
            match opcode {
                RvOpcode::Lb | RvOpcode::Lh | RvOpcode::Lbu | RvOpcode::Lhu | RvOpcode::Lwu => {
                    emit_load_mnemonic(out, opcode.mnemonic(), dst, base, offset, "t6")
                }
                RvOpcode::Lw => emit_load_word(out, dst, base, offset, "t6"),
                RvOpcode::Ld => emit_load_reg(out, dst, base, offset, "t6"),
                RvOpcode::Flw => emit_load_float(out, dst, base, offset, "t6"),
                RvOpcode::Fld => emit_load_double(out, dst, base, offset, "t6"),
                _ => unreachable!(),
            }
        }
        RvOpcode::Sb
        | RvOpcode::Sh
        | RvOpcode::Sw
        | RvOpcode::Sd
        | RvOpcode::Fsw
        | RvOpcode::Fsd => {
            let src = reg_name(&operands[0])?;
            let base = reg_name(&operands[1])?;
            let offset = load_store_offset(frame, &operands[2])?;
            match opcode {
                RvOpcode::Sb | RvOpcode::Sh => {
                    emit_store_mnemonic(out, opcode.mnemonic(), src, base, offset, "t6")
                }
                RvOpcode::Sw => emit_store_word(out, src, base, offset, "t6"),
                RvOpcode::Sd => emit_store_reg(out, src, base, offset, "t6"),
                RvOpcode::Fsw => emit_store_float(out, src, base, offset, "t6"),
                RvOpcode::Fsd => emit_store_double(out, src, base, offset, "t6"),
                _ => unreachable!(),
            }
        }
        RvOpcode::FcvtWS
        | RvOpcode::FcvtWuS
        | RvOpcode::FcvtLS
        | RvOpcode::FcvtLuS
        | RvOpcode::FcvtWD
        | RvOpcode::FcvtWuD
        | RvOpcode::FcvtLD
        | RvOpcode::FcvtLuD => {
            let dst = reg_name(&operands[0])?;
            let src = reg_name(&operands[1])?;
            out.push(format!("\t{} {dst}, {src}, rtz", opcode.mnemonic()));
        }
        RvOpcode::Jal => {
            let rd = reg_name(&operands[0])?;
            let target = block_operand(&operands[1])?;
            let target_label = block_label(&function.name, target);
            if rd == ZERO.name() && branch_ranges.needs_long_jump(block_id, inst_index, target) {
                emit_long_jump(out, &target_label);
            } else {
                out.push(format!("\tjal {rd}, {target_label}"));
            }
        }
        RvOpcode::Beq
        | RvOpcode::Bne
        | RvOpcode::Blt
        | RvOpcode::Bge
        | RvOpcode::Bltu
        | RvOpcode::Bgeu => {
            let lhs = reg_name(&operands[0])?;
            let rhs = reg_name(&operands[1])?;
            let target = block_operand(&operands[2])?;
            let target_label = block_label(&function.name, target);
            if branch_ranges.needs_long_conditional_branch(block_id, inst_index, target) {
                emit_long_conditional_branch(
                    out,
                    function,
                    long_branch_counter,
                    opcode,
                    lhs,
                    rhs,
                    &target_label,
                )?;
            } else {
                out.push(format!(
                    "\t{} {lhs}, {rhs}, {target_label}",
                    opcode.mnemonic()
                ));
            }
        }
        RvOpcode::Vsetvli | RvOpcode::Vsetivli => {
            emit_vector_set(opcode, operands, out)?;
        }
        RvOpcode::Vle8V
        | RvOpcode::Vle16V
        | RvOpcode::Vle32V
        | RvOpcode::Vle32VMasked
        | RvOpcode::Vle64V => {
            let dst = reg_name_at(operands, 0)?;
            let base = reg_name_at(operands, 1)?;
            if opcode == RvOpcode::Vle32VMasked {
                expect_v0_mask(operands, 2)?;
                out.push(format!("\tvle32.v {dst}, ({base}), v0.t"));
            } else {
                out.push(format!("\t{} {dst}, ({base})", opcode.mnemonic()));
            }
        }
        RvOpcode::Vse8V
        | RvOpcode::Vse8VMasked
        | RvOpcode::Vse16V
        | RvOpcode::Vse16VMasked
        | RvOpcode::Vse32V
        | RvOpcode::Vse32VMasked
        | RvOpcode::Vse64V
        | RvOpcode::Vse64VMasked => {
            let src = reg_name_at(operands, 0)?;
            let base = reg_name_at(operands, 1)?;
            if matches!(
                opcode,
                RvOpcode::Vse8VMasked
                    | RvOpcode::Vse16VMasked
                    | RvOpcode::Vse32VMasked
                    | RvOpcode::Vse64VMasked
            ) {
                expect_v0_mask(operands, 2)?;
                out.push(format!("\t{} {src}, ({base}), v0.t", opcode.mnemonic()));
            } else {
                out.push(format!("\t{} {src}, ({base})", opcode.mnemonic()));
            }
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

fn emit_vector_set(
    opcode: RvOpcode,
    operands: &[MachineOperand],
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    let rd = reg_name_at(operands, 0)?;
    let avl = match opcode {
        RvOpcode::Vsetvli => reg_name_at(operands, 1)?.to_string(),
        RvOpcode::Vsetivli => imm_at(operands, 1)?.to_string(),
        _ => {
            return Err(CompileError::new(
                "internal error: expected vector-set opcode",
            ));
        }
    };
    let sew = imm_at(operands, 2)?;
    let lmul = imm_at(operands, 3)?;
    if !matches!(sew, 8 | 16 | 32 | 64) || lmul != 1 {
        return Err(CompileError::new(
            "internal error: RVV emitter supports only integer SEW 8/16/32/64 with LMUL=1",
        ));
    }
    let tail = vector_policy(imm_at(operands, 4)?, "tu", "ta")?;
    let mask = vector_policy(imm_at(operands, 5)?, "mu", "ma")?;
    out.push(format!(
        "\t{} {rd}, {avl}, e{sew}, m1, {tail}, {mask}",
        opcode.mnemonic(),
    ));
    Ok(())
}

fn vector_policy(
    value: i64,
    undisturbed: &'static str,
    agnostic: &'static str,
) -> Result<&'static str, CompileError> {
    match value {
        0 => Ok(undisturbed),
        1 => Ok(agnostic),
        _ => Err(CompileError::new(
            "internal error: RVV policy operand must be zero or one",
        )),
    }
}

fn expect_v0_mask(operands: &[MachineOperand], index: usize) -> Result<(), CompileError> {
    let Some(operand) = operands.get(index) else {
        return Err(CompileError::new(
            "internal error: missing RVV mask operand",
        ));
    };
    if reg_name(operand)? == "v0" && reg_bank(operand)? == MachineRegBank::Mask {
        Ok(())
    } else {
        Err(CompileError::new(
            "internal error: masked RVV instruction requires v0.t",
        ))
    }
}

#[derive(Debug, Clone)]
struct BranchRangePlan {
    block_offsets: BTreeMap<u32, u64>,
    inst_offsets: BTreeMap<(u32, usize), u64>,
    epilogue_offset: u64,
}

impl BranchRangePlan {
    fn new(
        function: &MachineFunction,
        block_ids: &[MachineBlockId],
        prologue_block: Option<MachineBlockId>,
        prologue_size: u64,
    ) -> Self {
        let mut block_offsets = BTreeMap::new();
        let mut inst_offsets = BTreeMap::new();
        let mut offset = 0u64;
        for block_id in block_ids {
            block_offsets.insert(block_id.raw(), offset);
            // A branch to the gate label must execute the prologue, while the
            // first Machine instruction starts after it. Account for that
            // asymmetry when conservatively choosing long branch sequences.
            if prologue_block == Some(*block_id) {
                offset = offset.saturating_add(prologue_size);
            }
            let Some(block) = function.blocks.get(*block_id) else {
                continue;
            };
            for (inst_index, inst) in block.insts.iter().enumerate() {
                inst_offsets.insert((block_id.raw(), inst_index), offset);
                offset += estimated_inst_size_upper_bound(inst);
            }
        }
        Self {
            block_offsets,
            inst_offsets,
            epilogue_offset: offset,
        }
    }

    fn needs_long_conditional_branch(
        &self,
        block: MachineBlockId,
        inst_index: usize,
        target: MachineBlockId,
    ) -> bool {
        self.needs_long_block_transfer(block, inst_index, target, CONDITIONAL_BRANCH_SAFE_BYTES)
    }

    fn needs_long_jump(
        &self,
        block: MachineBlockId,
        inst_index: usize,
        target: MachineBlockId,
    ) -> bool {
        self.needs_long_block_transfer(block, inst_index, target, JAL_SAFE_BYTES)
    }

    fn needs_long_jump_to_epilogue(&self, block: MachineBlockId, inst_index: usize) -> bool {
        let Some(source) = self.inst_offsets.get(&(block.raw(), inst_index)).copied() else {
            return true;
        };
        source.abs_diff(self.epilogue_offset) > JAL_SAFE_BYTES
    }

    fn needs_long_block_transfer(
        &self,
        block: MachineBlockId,
        inst_index: usize,
        target: MachineBlockId,
        safe_bytes: u64,
    ) -> bool {
        let Some(source) = self.inst_offsets.get(&(block.raw(), inst_index)).copied() else {
            return true;
        };
        let Some(target) = self.block_offsets.get(&target.raw()).copied() else {
            return true;
        };
        source.abs_diff(target) > safe_bytes
    }
}

fn estimated_inst_size_upper_bound(inst: &MachineInst) -> u64 {
    match inst.opcode {
        MachineOpcode::Rv(opcode) if opcode.is_branch() => LONG_BRANCH_BYTES,
        MachineOpcode::Rv(RvOpcode::Jal) => LONG_JUMP_BYTES,
        MachineOpcode::Rv(RvOpcode::Lw | RvOpcode::Ld | RvOpcode::Flw | RvOpcode::Fld) => {
            load_store_inst_size_upper_bound(inst)
        }
        MachineOpcode::Rv(RvOpcode::Sw | RvOpcode::Sd | RvOpcode::Fsw | RvOpcode::Fsd) => {
            load_store_inst_size_upper_bound(inst)
        }
        MachineOpcode::Rv(_) => 4,
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => 4,
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm) => 32,
        MachineOpcode::Pseudo(PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress) => 40,
        MachineOpcode::Pseudo(PseudoOpcode::SpillLoad | PseudoOpcode::SpillStore) => 40,
        MachineOpcode::Pseudo(PseudoOpcode::Call) => 8,
        MachineOpcode::Pseudo(PseudoOpcode::Return) => LONG_JUMP_BYTES,
        // Two full-width `li` expansions plus the long default branch and
        // dispatch sequence fit below this conservative text-only bound.
        MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => 128,
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => {
            let pairs = inst.operands.len().div_ceil(2) as u64;
            // Each copy emits at most one final move, and every independent
            // cycle can require a scratch move. Two instructions per pair is
            // conservative even when every pair belongs to a separate cycle.
            pairs.saturating_mul(8)
        }
    }
}

fn load_store_inst_size_upper_bound(inst: &MachineInst) -> u64 {
    match inst.operands.get(2) {
        Some(MachineOperand::Imm(value)) if (-2048..=2047).contains(value) => 4,
        // Full-width `li` (32 bytes), address add, and the memory operation.
        Some(MachineOperand::Imm(_)) | Some(MachineOperand::FrameIndex(_)) => 40,
        _ => 4,
    }
}

fn emit_long_conditional_branch(
    out: &mut Vec<String>,
    function: &MachineFunction,
    long_branch_counter: &mut usize,
    opcode: RvOpcode,
    lhs: &str,
    rhs: &str,
    target_label: &str,
) -> Result<(), CompileError> {
    let skip_label = next_long_branch_label(function, long_branch_counter);
    let inverse = invert_branch_opcode(opcode)?;
    out.push(format!(
        "\t{} {lhs}, {rhs}, {skip_label}",
        inverse.mnemonic()
    ));
    emit_long_jump(out, target_label);
    out.push(format!("{skip_label}:"));
    Ok(())
}

fn emit_long_jump(out: &mut Vec<String>, target_label: &str) {
    out.push(format!("\tlla {}, {target_label}", T6.name()));
    out.push(format!("\tjalr {}, {}, 0", ZERO.name(), T6.name()));
}

fn next_long_branch_label(function: &MachineFunction, counter: &mut usize) -> String {
    let label = format!(".L_{}_longbr{}", function.name, *counter);
    *counter += 1;
    label
}

fn invert_branch_opcode(opcode: RvOpcode) -> Result<RvOpcode, CompileError> {
    match opcode {
        RvOpcode::Beq => Ok(RvOpcode::Bne),
        RvOpcode::Bne => Ok(RvOpcode::Beq),
        RvOpcode::Blt => Ok(RvOpcode::Bge),
        RvOpcode::Bge => Ok(RvOpcode::Blt),
        RvOpcode::Bltu => Ok(RvOpcode::Bgeu),
        RvOpcode::Bgeu => Ok(RvOpcode::Bltu),
        _ => Err(CompileError::new("internal error: expected branch opcode")),
    }
}

fn function_has_calls(function: &MachineFunction) -> bool {
    function
        .blocks
        .iter()
        .any(|(_, block)| block.insts.iter().any(MachineInst::is_call))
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

fn reg_bank(operand: &MachineOperand) -> Result<MachineRegBank, CompileError> {
    match operand {
        MachineOperand::Reg(MachineReg::Phys(reg)) => Ok(reg.bank()),
        MachineOperand::Reg(MachineReg::Virt(_)) => Err(CompileError::new(
            "internal error: virtual register reached machine emitter",
        )),
        _ => Err(CompileError::new(
            "internal error: expected register operand",
        )),
    }
}

fn reg_name_at(operands: &[MachineOperand], index: usize) -> Result<&'static str, CompileError> {
    let operand = operands
        .get(index)
        .ok_or_else(|| CompileError::new("internal error: missing register operand"))?;
    reg_name(operand)
}

fn imm_at(operands: &[MachineOperand], index: usize) -> Result<i64, CompileError> {
    let operand = operands
        .get(index)
        .ok_or_else(|| CompileError::new("internal error: missing immediate operand"))?;
    imm_value(operand)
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

fn label_operand(operand: &MachineOperand) -> Result<&str, CompileError> {
    match operand {
        MachineOperand::Label(label) => Ok(label),
        _ => Err(CompileError::new("internal error: expected label operand")),
    }
}

fn emit_move(
    out: &mut Vec<String>,
    dst: &str,
    src: &str,
    class: RegClass,
    bank: MachineRegBank,
    width: u8,
) {
    if dst == src {
        return;
    }
    match bank {
        MachineRegBank::Scalar => match class {
            RegClass::Int => out.push(format!("\tmv {dst}, {src}")),
            RegClass::Float if width == 64 => out.push(format!("\tfsgnj.d {dst}, {src}, {src}")),
            RegClass::Float => out.push(format!("\tfsgnj.s {dst}, {src}, {src}")),
        },
        MachineRegBank::Vector | MachineRegBank::Mask => {
            out.push(format!("\tvmv1r.v {dst}, {src}"));
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CopyPair {
    dst: String,
    src: String,
    class: RegClass,
    bank: MachineRegBank,
    width: u8,
}

fn emit_parallel_copy(
    operands: &[MachineOperand],
    copy_widths: &[u8],
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    let mut pending = Vec::new();
    for (pair_index, pair) in operands.chunks(2).enumerate() {
        let [dst, src] = pair else {
            continue;
        };
        let dst_name = reg_name(dst)?.to_string();
        let src_name = reg_name(src)?.to_string();
        let bank = reg_bank(dst)?;
        if bank != MachineRegBank::Scalar || reg_bank(src)? != MachineRegBank::Scalar {
            return Err(CompileError::new(
                "internal error: vector parallel copy has no allocated scratch register",
            ));
        }
        if dst_name != src_name {
            pending.push(CopyPair {
                dst: dst_name,
                src: src_name,
                class: reg_class(dst)?,
                bank,
                width: copy_widths.get(pair_index).copied().unwrap_or(32),
            });
        }
    }
    let int_scratch = parallel_copy_scratch(RegClass::Int);
    let float_scratch = parallel_copy_scratch(RegClass::Float);
    let int_scratch_used = pending
        .iter()
        .any(|copy| copy.dst == int_scratch || copy.src == int_scratch);
    let float_scratch_used = pending
        .iter()
        .any(|copy| copy.dst == float_scratch || copy.src == float_scratch);
    while !pending.is_empty() {
        if let Some(index) = pending
            .iter()
            .position(|copy| !pending.iter().any(|other| other.src == copy.dst))
        {
            let copy = pending.remove(index);
            emit_move(out, &copy.dst, &copy.src, copy.class, copy.bank, copy.width);
            continue;
        }

        let copy = pending[0].clone();
        let scratch = parallel_copy_scratch(copy.class);
        let scratch_used = match copy.class {
            RegClass::Int => int_scratch_used,
            RegClass::Float => float_scratch_used,
        };
        if scratch_used {
            return Err(CompileError::new(format!(
                "internal error: parallel copy uses reserved scratch register '{scratch}'"
            )));
        }
        emit_move(out, scratch, &copy.src, copy.class, copy.bank, copy.width);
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

#[cfg(test)]
mod tests {
    use crate::hir::symbol::SymbolId;

    use super::*;
    use crate::codegen::riscv::machine::target::{
        A0, A1, A2, A3, FA0, FA1, FA2, FT11, Rv64GcTarget,
    };

    #[test]
    fn parallel_copy_size_bound_covers_multiple_cycles() {
        let inst = MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(A3)),
                MachineOperand::reg(MachineReg::phys(A3)),
                MachineOperand::reg(MachineReg::phys(A2)),
            ],
        );
        let mut emitted = Vec::new();
        emit_parallel_copy(&inst.operands, &inst.copy_widths, &mut emitted)
            .expect("physical parallel copy should emit");

        // Each independent cycle needs its own scratch move. Branch-range
        // planning must bound all cycles, not just one cycle for the pseudo.
        assert!(
            emitted.len() as u64 * 4 <= estimated_inst_size_upper_bound(&inst),
            "emitted={emitted:?}"
        );
    }

    #[test]
    fn parallel_copy_rejects_reserved_float_scratch_conflict() {
        let target = Rv64GcTarget::default();
        assert!(target.is_reserved(FT11));
        assert!(!target.allocatable_regs(RegClass::Float).contains(&FT11));
        let operands = vec![
            MachineOperand::reg(MachineReg::phys(FA0)),
            MachineOperand::reg(MachineReg::phys(FA1)),
            MachineOperand::reg(MachineReg::phys(FA1)),
            MachineOperand::reg(MachineReg::phys(FA0)),
            MachineOperand::reg(MachineReg::phys(FT11)),
            MachineOperand::reg(MachineReg::phys(FA2)),
        ];
        let error = emit_parallel_copy(&operands, &[], &mut Vec::new())
            .expect_err("reserved scratch conflict must not emit incorrect moves");
        assert!(
            error
                .to_string()
                .contains("reserved scratch register 'ft11'")
        );
    }

    #[test]
    fn layout_prefers_the_deeper_loop_successor() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "layout");
        let entry = function.entry;
        let loop_header = function.append_block(Some("loop.header".to_string()));
        let loop_body = function.append_block(Some("loop.body".to_string()));
        let cold_exit = function.append_block(Some("cold.exit".to_string()));

        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bne),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    hard_zero(),
                    MachineOperand::block(loop_header),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![hard_zero(), MachineOperand::block(cold_exit)],
            ),
        );
        function.append_inst(
            loop_header,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![hard_zero(), MachineOperand::block(loop_body)],
            ),
        );
        function.append_inst(
            loop_body,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![hard_zero(), MachineOperand::block(loop_header)],
            ),
        );

        let layout = layout_machine_blocks(&function);
        assert_eq!(layout.first(), Some(&entry));
        assert_eq!(layout.get(1), Some(&loop_header));
    }

    #[test]
    fn fallthrough_tail_inverts_branch_to_omit_jump() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "layout");
        let entry = function.entry;
        let fallthrough = function.append_block(Some("fallthrough".to_string()));
        let other = function.append_block(Some("other".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bne),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    hard_zero(),
                    MachineOperand::block(fallthrough),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![hard_zero(), MachineOperand::block(other)],
            ),
        );

        let block = function.blocks.get(entry).expect("entry block");
        let tail = fallthrough_tail(block, fallthrough).expect("fallthrough rewrite");
        let (_, branch) = tail.rewritten_branch.expect("rewritten branch");
        assert_eq!(tail.omitted_jump, 1);
        assert_eq!(branch.opcode, MachineOpcode::Rv(RvOpcode::Beq));
        assert_eq!(branch.operands[2], MachineOperand::block(other));
    }
}
