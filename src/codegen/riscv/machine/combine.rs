use std::collections::{BTreeMap, HashSet};

use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    PhysReg, PseudoOpcode, RegClass, RvOpcode, opcode::OperandProfile, target::ZERO,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineCombineStats {
    pub producer_copies_folded: usize,
    pub physical_producer_copies_folded: usize,
    pub compare_branches_fused: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineLoopBranchStats {
    pub loops_rotated: usize,
}

/// Turns a strict two-block top-tested loop into a guarded bottom-tested loop.
///
/// The header is deliberately retained as the zero-trip guard. Only the steady
/// state backedge moves to the body, so entries that execute zero iterations
/// keep their original behavior. The narrow CFG shape is also what makes it
/// safe to reuse the header branch operands after loop-carried copies in the
/// body without reconstructing higher-level phi information.
pub fn rotate_machine_loop_branches(function: &mut MachineFunction) -> MachineLoopBranchStats {
    let predecessors = machine_block_predecessors(function);
    let candidates = function
        .blocks
        .iter()
        .filter_map(|(header, _)| loop_rotation_candidate(function, &predecessors, header))
        .collect::<Vec<_>>();
    let mut stats = MachineLoopBranchStats::default();

    for candidate in candidates {
        let Some(body) = function.blocks.get_mut(candidate.body) else {
            continue;
        };
        if body.insts.last() != Some(&candidate.old_backedge) {
            continue;
        }

        // PERF: The old steady state executed the header branch and a body
        // `jal` every iteration. Testing the copied induction at the bottom
        // leaves one conditional backedge on the BOOM hot path. The extra exit
        // jump is cold and becomes fallthrough during final block layout.
        body.insts.pop();
        body.insts.push(candidate.bottom_branch);
        body.insts.push(candidate.exit_jump);
        stats.loops_rotated += 1;
    }

    stats
}

#[derive(Debug)]
struct MachineLoopRotationCandidate {
    body: MachineBlockId,
    old_backedge: MachineInst,
    bottom_branch: MachineInst,
    exit_jump: MachineInst,
}

fn loop_rotation_candidate(
    function: &MachineFunction,
    predecessors: &[Vec<MachineBlockId>],
    header: MachineBlockId,
) -> Option<MachineLoopRotationCandidate> {
    let header_block = function.blocks.get(header)?;
    let [condition, header_jump] = header_block.insts.as_slice() else {
        return None;
    };
    let (condition_opcode, lhs, rhs, condition_target) = parse_integer_branch(condition)?;
    let jump_target = parse_zero_jump(header_jump)?;
    if condition_target == jump_target {
        return None;
    }

    let mut body_choice = None;
    for (body, exit, condition_enters_body) in [
        (jump_target, condition_target, false),
        (condition_target, jump_target, true),
    ] {
        let Some(body_block) = function.blocks.get(body) else {
            continue;
        };
        let Some(old_backedge) = body_block.insts.last() else {
            continue;
        };
        if parse_zero_jump(old_backedge) != Some(header)
            || block_predecessors(predecessors, body) != [header]
        {
            continue;
        }
        if body_choice.is_some() {
            return None;
        }
        body_choice = Some((body, exit, condition_enters_body, old_backedge.clone()));
    }
    let (body, exit, condition_enters_body, old_backedge) = body_choice?;

    let header_predecessors = block_predecessors(predecessors, header);
    let outside_predecessors = header_predecessors
        .iter()
        .filter(|predecessor| **predecessor != body)
        .count();
    if !header_predecessors.contains(&body)
        || (header == function.entry && outside_predecessors != 0)
        || (header != function.entry && outside_predecessors != 1)
    {
        return None;
    }

    let bottom_opcode = if condition_enters_body {
        condition_opcode
    } else {
        invert_integer_branch(condition_opcode)?
    };
    Some(MachineLoopRotationCandidate {
        body,
        old_backedge,
        bottom_branch: MachineInst::new(
            MachineOpcode::Rv(bottom_opcode),
            vec![lhs, rhs, MachineOperand::block(body)],
        ),
        exit_jump: zero_jump(exit),
    })
}

fn machine_block_predecessors(function: &MachineFunction) -> Vec<Vec<MachineBlockId>> {
    let mut predecessors = vec![Vec::new(); function.blocks.len()];
    for (block_id, block) in function.blocks.iter() {
        for successor in function.block_successors(block) {
            let Some(successor_predecessors) = predecessors.get_mut(successor.raw() as usize)
            else {
                continue;
            };
            if !successor_predecessors.contains(&block_id) {
                successor_predecessors.push(block_id);
            }
        }
    }
    predecessors
}

fn block_predecessors(
    predecessors: &[Vec<MachineBlockId>],
    block: MachineBlockId,
) -> &[MachineBlockId] {
    predecessors
        .get(block.raw() as usize)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn parse_integer_branch(
    inst: &MachineInst,
) -> Option<(RvOpcode, MachineOperand, MachineOperand, MachineBlockId)> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }
    let opcode = match inst.opcode {
        MachineOpcode::Rv(
            opcode @ (RvOpcode::Beq
            | RvOpcode::Bne
            | RvOpcode::Blt
            | RvOpcode::Bge
            | RvOpcode::Bltu
            | RvOpcode::Bgeu),
        ) => opcode,
        _ => return None,
    };
    let [
        lhs @ MachineOperand::Reg(_),
        rhs @ MachineOperand::Reg(_),
        MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((opcode, lhs.clone(), rhs.clone(), *target))
}

fn invert_integer_branch(opcode: RvOpcode) -> Option<RvOpcode> {
    Some(match opcode {
        RvOpcode::Beq => RvOpcode::Bne,
        RvOpcode::Bne => RvOpcode::Beq,
        RvOpcode::Blt => RvOpcode::Bge,
        RvOpcode::Bge => RvOpcode::Blt,
        RvOpcode::Bltu => RvOpcode::Bgeu,
        RvOpcode::Bgeu => RvOpcode::Bltu,
        _ => return None,
    })
}

fn parse_zero_jump(inst: &MachineInst) -> Option<MachineBlockId> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Phys(reg)),
        MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (inst.opcode == MachineOpcode::Rv(RvOpcode::Jal) && *reg == ZERO).then_some(*target)
}

fn zero_jump(target: MachineBlockId) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Jal),
        vec![
            MachineOperand::reg(MachineReg::phys(ZERO)),
            MachineOperand::block(target),
        ],
    )
}

pub fn combine_machine_producer_copies(function: &mut MachineFunction) -> MachineCombineStats {
    let uses = count_vreg_uses(function);
    let defs = count_vreg_defs(function);
    let classes = function
        .vregs
        .iter()
        .map(|(_, decl)| decl.class)
        .collect::<Vec<_>>();
    let mut stats = MachineCombineStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(dst) = foldable_producer_copy(&classes, &block.insts, index, &uses, &defs) {
                if let Some(operand) = block.insts[index].operands.first_mut() {
                    *operand = MachineOperand::reg(dst);
                }
                block.insts.remove(index + 1);
                stats.producer_copies_folded += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

pub fn fuse_machine_compare_branches(function: &mut MachineFunction) -> MachineCombineStats {
    let uses = count_vreg_uses(function);
    let defs = count_vreg_defs(function);
    let mut stats = MachineCombineStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(branch) = fused_compare_branch(&block.insts, index, &uses, &defs) {
                block.insts[index + 1] = branch;
                block.insts.remove(index);
                stats.compare_branches_fused += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

pub fn fold_physical_producer_copies(function: &mut MachineFunction) -> MachineCombineStats {
    let mut stats = MachineCombineStats::default();
    let liveness = analyze_physical_block_liveness(function);

    for (block_id, block) in function.blocks.iter_mut() {
        let live_out = liveness.get(&block_id.raw()).map(|block| &block.live_out);
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(copy_index) = foldable_physical_producer_copy(&block.insts, index, live_out)
            {
                let copy_dst = physical_copy_dst(&block.insts[copy_index])
                    .expect("foldable physical producer copy has a destination");
                if let Some(operand) = block.insts[index].operands.first_mut() {
                    *operand = MachineOperand::reg(MachineReg::phys(copy_dst));
                }
                block.insts.remove(copy_index);
                stats.physical_producer_copies_folded += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

fn fused_compare_branch(
    insts: &[MachineInst],
    index: usize,
    uses: &[usize],
    defs: &[usize],
) -> Option<MachineInst> {
    let compare = insts.get(index)?;
    let branch = insts.get(index + 1)?;
    let (unsigned, predicate, lhs, rhs) = parse_slt_compare(compare)?;
    let MachineReg::Virt(predicate_vreg) = predicate else {
        return None;
    };
    if defs
        .get(predicate_vreg.raw() as usize)
        .copied()
        .unwrap_or(0)
        != 1
        || uses
            .get(predicate_vreg.raw() as usize)
            .copied()
            .unwrap_or(0)
            != 1
    {
        return None;
    }
    let (branch_opcode, target) = parse_zero_predicate_branch(branch, predicate)?;
    let fused_opcode = match (branch_opcode, unsigned) {
        (RvOpcode::Bne, false) => RvOpcode::Blt,
        (RvOpcode::Beq, false) => RvOpcode::Bge,
        (RvOpcode::Bne, true) => RvOpcode::Bltu,
        (RvOpcode::Beq, true) => RvOpcode::Bgeu,
        _ => return None,
    };
    Some(MachineInst::new(
        MachineOpcode::Rv(fused_opcode),
        vec![MachineOperand::reg(lhs), MachineOperand::reg(rhs), target],
    ))
}

fn parse_slt_compare(inst: &MachineInst) -> Option<(bool, MachineReg, MachineReg, MachineReg)> {
    let unsigned = match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Slt) => false,
        MachineOpcode::Rv(RvOpcode::Sltu) => true,
        _ => return None,
    };
    let [
        MachineOperand::Reg(dst),
        MachineOperand::Reg(lhs),
        MachineOperand::Reg(rhs),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((unsigned, *dst, *lhs, *rhs))
}

fn parse_zero_predicate_branch(
    inst: &MachineInst,
    predicate: MachineReg,
) -> Option<(RvOpcode, MachineOperand)> {
    let opcode = match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Beq) => RvOpcode::Beq,
        MachineOpcode::Rv(RvOpcode::Bne) => RvOpcode::Bne,
        _ => return None,
    };
    let [
        MachineOperand::Reg(lhs),
        MachineOperand::Reg(rhs),
        target @ MachineOperand::Block(_),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    if (*lhs == predicate && *rhs == MachineReg::Phys(super::target::ZERO))
        || (*rhs == predicate && *lhs == MachineReg::Phys(super::target::ZERO))
    {
        Some((opcode, target.clone()))
    } else {
        None
    }
}

fn foldable_producer_copy(
    classes: &[RegClass],
    insts: &[MachineInst],
    index: usize,
    uses: &[usize],
    defs: &[usize],
) -> Option<MachineReg> {
    let producer = insts.get(index)?;
    let copy = insts.get(index + 1)?;
    let producer_class = rewritable_producer_class(producer)?;
    let [MachineOperand::Reg(copy_dst), MachineOperand::Reg(copy_src)] = copy.operands.as_slice()
    else {
        return None;
    };
    if copy.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy)
        || copy_dst == copy_src
        || *copy_dst == MachineReg::Phys(super::target::ZERO)
    {
        return None;
    }

    let producer_dst = producer.operands.first()?;
    if producer_dst != &MachineOperand::reg(*copy_src) {
        return None;
    }
    let MachineReg::Virt(src_vreg) = copy_src else {
        return None;
    };
    if defs.get(src_vreg.raw() as usize).copied().unwrap_or(0) != 1
        || uses.get(src_vreg.raw() as usize).copied().unwrap_or(0) != 1
        || reg_class(classes, *copy_dst)? != producer_class
        || !copy_destination_is_single_def_vreg_or_phys(*copy_dst, defs)
    {
        return None;
    }

    Some(*copy_dst)
}

const MAX_PHYSICAL_COPY_FOLD_DISTANCE: usize = 6;

fn foldable_physical_producer_copy(
    insts: &[MachineInst],
    index: usize,
    live_out: Option<&HashSet<PhysReg>>,
) -> Option<usize> {
    let producer = insts.get(index)?;
    let producer_dst = physical_copy_rewritable_producer_dst(producer)?;
    if producer_dst == super::target::ZERO {
        return None;
    }
    let scan_end = insts.len().min(index + MAX_PHYSICAL_COPY_FOLD_DISTANCE + 1);

    for copy_index in index + 1..scan_end {
        let copy = insts.get(copy_index)?;
        if let Some((copy_dst, copy_src)) = physical_copy_regs(copy) {
            if copy_src == producer_dst
                && copy_dst != producer_dst
                && copy_dst.class() == producer_dst.class()
                && copy_dst != super::target::ZERO
                && !physical_copy_fold_clobbers_live_reg(
                    &insts[index + 1..copy_index],
                    producer_dst,
                    copy_dst,
                )
                && !physical_reg_live_after(insts, copy_index, live_out, producer_dst)
            {
                return Some(copy_index);
            }
        }
        if inst_mentions_phys_reg(copy, producer_dst) || copy.is_branch() || copy.is_call() {
            return None;
        }
    }
    None
}

fn physical_copy_rewritable_producer_dst(inst: &MachineInst) -> Option<PhysReg> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }

    if !physical_copy_rewritable_producer_opcode(inst.opcode) {
        return None;
    }

    let MachineOperand::Reg(MachineReg::Phys(dst)) = inst.operands.first()? else {
        return None;
    };
    Some(*dst)
}

fn physical_copy_rewritable_producer_opcode(opcode: MachineOpcode) -> bool {
    match opcode {
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm) => true,
        MachineOpcode::Rv(opcode) => {
            // Post-RA retargeting is limited to single-result, side-effect-free
            // producers; memory, control-flow, and CSR ops stay out of this peephole.
            rv_def_class(opcode).is_some()
                && matches!(
                    opcode.profile(),
                    OperandProfile::R { .. }
                        | OperandProfile::I { .. }
                        | OperandProfile::Unary { .. }
                )
        }
        MachineOpcode::Pseudo(_) => false,
    }
}

fn physical_copy_dst(inst: &MachineInst) -> Option<PhysReg> {
    physical_copy_regs(inst).map(|(dst, _)| dst)
}

fn physical_copy_regs(inst: &MachineInst) -> Option<(PhysReg, PhysReg)> {
    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Phys(dst)),
        MachineOperand::Reg(MachineReg::Phys(src)),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((*dst, *src))
}

fn physical_copy_fold_clobbers_live_reg(
    insts: &[MachineInst],
    producer_dst: PhysReg,
    copy_dst: PhysReg,
) -> bool {
    insts.iter().any(|inst| {
        inst.is_branch()
            || inst.is_call()
            || !inst.implicit_uses.is_empty()
            || !inst.implicit_defs.is_empty()
            || inst_mentions_phys_reg(inst, producer_dst)
            || inst_mentions_phys_reg(inst, copy_dst)
    })
}

fn inst_mentions_phys_reg(inst: &MachineInst, reg: PhysReg) -> bool {
    inst.implicit_uses.contains(&reg)
        || inst.implicit_defs.contains(&reg)
        || inst.operands.iter().any(|operand| {
            matches!(operand, MachineOperand::Reg(MachineReg::Phys(phys)) if *phys == reg)
    })
}

pub(super) fn physical_reg_live_after(
    insts: &[MachineInst],
    index: usize,
    live_out: Option<&HashSet<PhysReg>>,
    reg: PhysReg,
) -> bool {
    let mut live = live_out.cloned().unwrap_or_default();
    for inst in insts.iter().skip(index + 1).rev() {
        for def in physical_inst_defs(inst) {
            live.remove(&def);
        }
        for use_reg in physical_inst_uses(inst) {
            live.insert(use_reg);
        }
    }
    live.contains(&reg)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct PhysicalBlockLiveness {
    uses: HashSet<PhysReg>,
    defs: HashSet<PhysReg>,
    live_in: HashSet<PhysReg>,
    pub(super) live_out: HashSet<PhysReg>,
    successors: Vec<super::MachineBlockId>,
}

pub(super) fn analyze_physical_block_liveness(
    function: &MachineFunction,
) -> BTreeMap<u32, PhysicalBlockLiveness> {
    let mut liveness = BTreeMap::new();
    for (block_id, block) in function.blocks.iter() {
        let mut uses = HashSet::new();
        let mut defs = HashSet::new();
        for inst in &block.insts {
            for reg in physical_inst_uses(inst) {
                if !defs.contains(&reg) {
                    uses.insert(reg);
                }
            }
            for reg in physical_inst_defs(inst) {
                defs.insert(reg);
            }
        }
        liveness.insert(
            block_id.raw(),
            PhysicalBlockLiveness {
                uses,
                defs,
                live_in: HashSet::new(),
                live_out: HashSet::new(),
                successors: function.block_successors(block),
            },
        );
    }

    let keys = liveness.keys().copied().collect::<Vec<_>>();
    loop {
        let mut changed = false;
        for block in keys.iter().rev() {
            let mut next_out = HashSet::new();
            if let Some(info) = liveness.get(block) {
                for successor in &info.successors {
                    if let Some(successor_info) = liveness.get(&successor.raw()) {
                        next_out.extend(successor_info.live_in.iter().copied());
                    }
                }
            }

            let Some(info) = liveness.get(block) else {
                continue;
            };
            let mut next_in = info.uses.clone();
            for reg in &next_out {
                if !info.defs.contains(reg) {
                    next_in.insert(*reg);
                }
            }
            if info.live_in != next_in || info.live_out != next_out {
                let info = liveness
                    .get_mut(block)
                    .expect("physical liveness block must exist");
                info.live_in = next_in;
                info.live_out = next_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    liveness
}

fn physical_inst_uses(inst: &MachineInst) -> Vec<PhysReg> {
    let mut uses = inst.implicit_uses.clone();
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => {
            collect_physical_operands(inst.operands.get(1..).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => {
            for pair in inst.operands.chunks(2) {
                if let Some(src) = pair.get(1) {
                    collect_physical_operand(src, &mut uses);
                }
            }
        }
        MachineOpcode::Pseudo(PseudoOpcode::Call) | MachineOpcode::Pseudo(PseudoOpcode::Return) => {
        }
        MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => {
            collect_physical_operands(inst.operands.get(0..1).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Pseudo(
            PseudoOpcode::LoadImm | PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress,
        ) => {}
        MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => {
            collect_physical_operands(inst.operands.get(1..).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore) => {
            collect_physical_operands(&inst.operands, &mut uses);
        }
        MachineOpcode::Rv(_) if rewritable_producer_class(inst).is_some() => {
            collect_physical_operands(inst.operands.get(1..).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Rv(_) => {
            collect_physical_operands(&inst.operands, &mut uses);
        }
    }
    uses
}

fn physical_inst_defs(inst: &MachineInst) -> Vec<PhysReg> {
    let mut defs = inst.implicit_defs.clone();
    for operand in def_operands(inst) {
        collect_physical_operand(operand, &mut defs);
    }
    defs
}

fn collect_physical_operands(operands: &[MachineOperand], regs: &mut Vec<PhysReg>) {
    for operand in operands {
        collect_physical_operand(operand, regs);
    }
}

fn collect_physical_operand(operand: &MachineOperand, regs: &mut Vec<PhysReg>) {
    if let MachineOperand::Reg(MachineReg::Phys(reg)) = operand {
        regs.push(*reg);
    }
}

fn copy_destination_is_single_def_vreg_or_phys(reg: MachineReg, defs: &[usize]) -> bool {
    match reg {
        MachineReg::Phys(_) => true,
        MachineReg::Virt(vreg) => defs.get(vreg.raw() as usize).copied().unwrap_or(0) == 1,
    }
}

fn count_vreg_uses(function: &MachineFunction) -> Vec<usize> {
    let mut uses = vec![0usize; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in use_operands(inst) {
                if let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand {
                    uses[vreg.raw() as usize] += 1;
                }
            }
        }
    }
    uses
}

fn count_vreg_defs(function: &MachineFunction) -> Vec<usize> {
    let mut defs = vec![0usize; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in def_operands(inst) {
                if let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand {
                    defs[vreg.raw() as usize] += 1;
                }
            }
        }
    }
    defs
}

fn rewritable_producer_class(inst: &MachineInst) -> Option<RegClass> {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress) => Some(RegClass::Int),
        MachineOpcode::Rv(opcode) => rv_def_class(opcode),
        MachineOpcode::Pseudo(_) => None,
    }
}

fn rv_def_class(opcode: RvOpcode) -> Option<RegClass> {
    match opcode {
        RvOpcode::Lw
        | RvOpcode::Ld
        | RvOpcode::Addi
        | RvOpcode::Slti
        | RvOpcode::Sltiu
        | RvOpcode::Xori
        | RvOpcode::Ori
        | RvOpcode::Andi
        | RvOpcode::Slli
        | RvOpcode::Srli
        | RvOpcode::Srai
        | RvOpcode::Addiw
        | RvOpcode::Slliw
        | RvOpcode::Srliw
        | RvOpcode::Sraiw
        | RvOpcode::Add
        | RvOpcode::Sub
        | RvOpcode::Sll
        | RvOpcode::Slt
        | RvOpcode::Sltu
        | RvOpcode::Xor
        | RvOpcode::Srl
        | RvOpcode::Sra
        | RvOpcode::Or
        | RvOpcode::And
        | RvOpcode::Addw
        | RvOpcode::Subw
        | RvOpcode::Sllw
        | RvOpcode::Srlw
        | RvOpcode::Sraw
        | RvOpcode::Mul
        | RvOpcode::Div
        | RvOpcode::Rem
        | RvOpcode::Mulw
        | RvOpcode::Divw
        | RvOpcode::Remw
        | RvOpcode::FmvXW
        | RvOpcode::FeqS
        | RvOpcode::FltS
        | RvOpcode::FleS => Some(RegClass::Int),
        RvOpcode::Flw
        | RvOpcode::Fld
        | RvOpcode::FaddS
        | RvOpcode::FsubS
        | RvOpcode::FmulS
        | RvOpcode::FdivS
        | RvOpcode::FsgnjS
        | RvOpcode::FsgnjnS
        | RvOpcode::FsgnjxS
        | RvOpcode::FcvtSW
        | RvOpcode::FmvWX => Some(RegClass::Float),
        _ => None,
    }
}

fn def_operand(inst: &MachineInst) -> Option<&MachineOperand> {
    rewritable_producer_class(inst)?;
    inst.operands.first()
}

fn def_operands(inst: &MachineInst) -> Vec<&MachineOperand> {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => {
            inst.operands.first().into_iter().collect()
        }
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => inst
            .operands
            .chunks(2)
            .filter_map(|pair| pair.first())
            .collect(),
        MachineOpcode::Rv(_) => def_operand(inst).into_iter().collect(),
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore)
        | MachineOpcode::Pseudo(PseudoOpcode::Call)
        | MachineOpcode::Pseudo(PseudoOpcode::Return)
        | MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => Vec::new(),
    }
}

fn use_operands(inst: &MachineInst) -> &[MachineOperand] {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => inst.operands.get(1..).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => &inst.operands,
        MachineOpcode::Pseudo(PseudoOpcode::Call) | MachineOpcode::Pseudo(PseudoOpcode::Return) => {
            &[]
        }
        MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => inst.operands.get(0..1).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress) => &[],
        MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => inst.operands.get(1..).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore) => &inst.operands,
        MachineOpcode::Rv(_) if rewritable_producer_class(inst).is_some() => {
            inst.operands.get(1..).unwrap_or(&[])
        }
        MachineOpcode::Rv(_) => &inst.operands,
    }
}

fn reg_class(classes: &[RegClass], reg: MachineReg) -> Option<RegClass> {
    match reg {
        MachineReg::Phys(reg) => Some(reg.class()),
        MachineReg::Virt(vreg) => classes.get(vreg.raw() as usize).copied(),
    }
}
