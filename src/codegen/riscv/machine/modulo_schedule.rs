use std::collections::BTreeMap;

use super::liveness::{MachineInstLocation, collect_inst_accesses, summarize_machine_vregs};
use super::loop_cursor::{CountedMachineLoop, analyze_counted_machine_loop_region};
use super::loop_info::{MachineLoopInfo, MachineNaturalLoop};
use super::sched_model::{InstructionSchedClass, MachineSchedModel, SchedResource};
use super::schedule_dag::{
    SchedEdge, SchedEdgeKind, SchedEdgeReason, ScheduleDag, ScheduleDagError,
};
use super::{MachineBlockId, MachineFunction, MachineReg, MachineRegAccess, MachineRegBank};
use crate::error::CompileError;

const MAX_MODULO_SCHEDULE_CANDIDATES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModuloInitiationInterval {
    pub(crate) recurrence: u32,
    pub(crate) resources: u32,
    pub(crate) minimum: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ModuloEligibilityStats {
    pub(crate) loops_seen: usize,
    pub(crate) candidates: usize,
    pub(crate) schedules_found: usize,
    pub(crate) rejected_cfg: usize,
    pub(crate) rejected_control: usize,
    pub(crate) rejected_opcode: usize,
    pub(crate) rejected_register: usize,
    pub(crate) rejected_live_out: usize,
    pub(crate) rejected_dependence: usize,
    pub(crate) rejected_unprofitable: usize,
    pub(crate) rejected_budget: usize,
    pub(crate) normalized_constant_breaks: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModuloLoopPlan {
    counted: CountedMachineLoop,
    pub(crate) loop_block: MachineBlockId,
    pub(crate) preheader: MachineBlockId,
    pub(crate) exit: MachineBlockId,
    pub(crate) body_locations: Vec<MachineInstLocation>,
    pub(crate) dag: ScheduleDag,
    pub(crate) lower_bound: ModuloInitiationInterval,
    pub(crate) schedule: ModuloSchedule,
    schedule_candidates: Vec<ModuloSchedule>,
    live_outs: Vec<ModuloLiveOut>,
    pub(crate) codegen_permitted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModuloLiveOut {
    source_node: usize,
    register: super::MachineVRegId,
}

pub(crate) fn analyze_modulo_loops(
    function: &MachineFunction,
    model: &MachineSchedModel,
    budget: ModuloSearchBudget,
) -> (Vec<ModuloLoopPlan>, ModuloEligibilityStats) {
    let mut stats = ModuloEligibilityStats::default();
    let Some(loop_info) = MachineLoopInfo::new(function) else {
        stats.rejected_cfg = 1;
        return (Vec::new(), stats);
    };
    let summaries = summarize_machine_vregs(function);
    let mut plans = Vec::new();
    for natural in loop_info.loops() {
        stats.loops_seen += 1;
        let Some(latch) = natural.latches.first().copied() else {
            stats.rejected_control += 1;
            continue;
        };
        let Some((iv, _, _)) = parse_counted_latch(function, latch, natural.header) else {
            stats.rejected_control += 1;
            continue;
        };
        let Some(summary) = summaries.get(&iv.raw()) else {
            stats.rejected_control += 1;
            continue;
        };
        let internal_iv_uses = summary
            .uses
            .iter()
            .copied()
            .filter(|location| natural.blocks.contains(&location.block))
            .collect::<Vec<_>>();
        let Some(counted) =
            analyze_counted_machine_loop_region(function, natural, &internal_iv_uses)
        else {
            stats.rejected_control += 1;
            continue;
        };
        if natural.preheader != Some(counted.preheader) {
            stats.rejected_cfg += 1;
            continue;
        }
        stats.candidates += 1;
        let Some(body_locations) =
            collect_linear_loop_body(function, &loop_info, natural, &counted)
        else {
            stats.rejected_cfg += 1;
            continue;
        };
        let body = body_locations
            .iter()
            .filter_map(|location| {
                function
                    .blocks
                    .get(location.block)
                    .and_then(|block| block.insts.get(location.index))
                    .cloned()
            })
            .collect::<Vec<_>>();
        if body.len() != body_locations.len() || body.is_empty() {
            stats.rejected_control += 1;
            continue;
        }
        if body.iter().any(|inst| {
            inst.is_branch()
                || collect_inst_accesses(inst)
                    .into_iter()
                    .any(|access| match access {
                        MachineRegAccess::FixedUse(reg) => reg != super::target::ZERO,
                        MachineRegAccess::FixedDef(_) => true,
                        MachineRegAccess::Use(vreg) | MachineRegAccess::Def(vreg) => function
                            .vregs
                            .get(vreg)
                            .is_none_or(|declaration| declaration.bank != MachineRegBank::Scalar),
                    })
        }) {
            stats.rejected_register += 1;
            continue;
        }
        if body.iter().any(|inst| !modulo_opcode_is_legal(inst)) {
            stats.rejected_opcode += 1;
            continue;
        }
        let dag = match ScheduleDag::build_loop(&body, model) {
            Ok(dag) => dag,
            Err(ScheduleDagError::Model(_)) => {
                stats.rejected_opcode += 1;
                continue;
            }
            Err(_) => {
                stats.rejected_dependence += 1;
                continue;
            }
        };
        if !loop_carried_register_seeds_are_live_in(function, &counted, &dag) {
            stats.rejected_live_out += 1;
            continue;
        }
        let Some(live_outs) = collect_loop_live_outs(function, &counted, &body) else {
            stats.rejected_live_out += 1;
            continue;
        };
        let lower_bound = match minimum_initiation_interval(&dag, model) {
            Ok(lower_bound) => lower_bound,
            Err(_) => {
                stats.rejected_dependence += 1;
                continue;
            }
        };
        let Some(original_cycles) = estimated_serial_cycles(&dag) else {
            stats.rejected_dependence += 1;
            continue;
        };
        if lower_bound.minimum >= original_cycles {
            stats.rejected_unprofitable += 1;
            continue;
        }
        let mut schedules = Vec::new();
        let mut terminal_rejection = false;
        for ii in lower_bound.minimum..original_cycles {
            match find_modulo_schedules(&dag, model, ii, budget) {
                Ok(mut found) => {
                    schedules.append(&mut found);
                    if schedules.len() >= MAX_MODULO_SCHEDULE_CANDIDATES {
                        break;
                    }
                }
                Err(ModuloScheduleError::NoSchedule) => {}
                Err(ModuloScheduleError::SearchBudgetExhausted) => {
                    stats.rejected_budget += 1;
                    terminal_rejection = true;
                    break;
                }
                Err(_) => {
                    stats.rejected_dependence += 1;
                    terminal_rejection = true;
                    break;
                }
            }
        }
        schedules.retain(|schedule| {
            schedule
                .cycles
                .iter()
                .any(|cycle| *cycle >= i64::from(schedule.initiation_interval))
        });
        schedules.truncate(MAX_MODULO_SCHEDULE_CANDIDATES);
        let Some(schedule) = schedules.first().cloned() else {
            if !terminal_rejection {
                stats.rejected_unprofitable += 1;
            }
            continue;
        };
        stats.schedules_found += schedules.len();
        plans.push(ModuloLoopPlan {
            counted,
            loop_block: counted.loop_block,
            preheader: counted.preheader,
            exit: counted.exit,
            body_locations,
            dag,
            lower_bound,
            schedule,
            schedule_candidates: schedules,
            live_outs,
            codegen_permitted: model.permits_codegen(),
        });
    }
    (plans, stats)
}

/// Forms one straight-line semantic iteration from a natural-loop CFG.
///
/// Machine SMS cannot speculate a conditional path on scalar RV64.  The
/// admitted multi-block shape is therefore a single-entry chain ending in the
/// unique counted latch.  Safe MIR if-conversion may have removed an internal
/// condition before this point; any condition that still has two distinct CFG
/// successors remains on the scalar path.
fn collect_linear_loop_body(
    function: &MachineFunction,
    loop_info: &MachineLoopInfo,
    natural: &MachineNaturalLoop,
    counted: &CountedMachineLoop,
) -> Option<Vec<MachineInstLocation>> {
    let semantic_iv_use = natural.blocks.iter().copied().any(|block_id| {
        function.blocks.get(block_id).is_some_and(|block| {
            block.insts.iter().enumerate().any(|(index, inst)| {
                let location = MachineInstLocation {
                    block: block_id,
                    index,
                };
                location != counted.iv_update
                    && location != counted.bottom_branch
                    && collect_inst_accesses(inst)
                        .into_iter()
                        .any(|access| access == MachineRegAccess::Use(counted.iv))
            })
        })
    });
    let mut blocks = Vec::with_capacity(natural.blocks.len());
    let mut current = natural.header;
    loop {
        if blocks.contains(&current) || !natural.blocks.contains(&current) {
            return None;
        }
        blocks.push(current);
        if current == counted.latch_block {
            break;
        }
        let inside = loop_info
            .cfg()
            .successors(current)
            .iter()
            .copied()
            .filter(|successor| natural.blocks.contains(successor))
            .collect::<Vec<_>>();
        let outside = loop_info
            .cfg()
            .successors(current)
            .iter()
            .any(|successor| !natural.blocks.contains(successor));
        let [next] = inside.as_slice() else {
            return None;
        };
        if outside {
            return None;
        }
        current = *next;
    }
    if blocks.len() != natural.blocks.len() {
        return None;
    }

    let latch_successors = loop_info.cfg().successors(counted.latch_block);
    if !latch_successors.contains(&natural.header)
        || !latch_successors.contains(&counted.exit)
        || latch_successors.len() != usize::from(natural.header != counted.exit) + 1
    {
        return None;
    }

    let mut locations = Vec::new();
    for block_id in blocks {
        let block = function.blocks.get(block_id)?;
        if block_id == counted.latch_block {
            if counted.bottom_branch.block != block_id
                || counted.bottom_branch.index.checked_add(2) != Some(block.insts.len())
                || block
                    .insts
                    .iter()
                    .enumerate()
                    .any(|(index, inst)| inst.is_branch() && index < counted.bottom_branch.index)
            {
                return None;
            }
        } else {
            let next = blocks_successor(function, block)?;
            if !natural.blocks.contains(&next)
                || block
                    .insts
                    .iter()
                    .take(block.insts.len().saturating_sub(1))
                    .any(super::MachineInst::is_branch)
            {
                return None;
            }
        }
        for (index, inst) in block.insts.iter().enumerate() {
            let location = MachineInstLocation {
                block: block_id,
                index,
            };
            if (!semantic_iv_use && (location == counted.iv_update || location == counted.iv_latch))
                || location == counted.bottom_branch
                || inst.is_branch()
            {
                continue;
            }
            locations.push(location);
        }
    }
    Some(locations)
}

fn blocks_successor(
    _function: &MachineFunction,
    block: &super::MachineBlock,
) -> Option<MachineBlockId> {
    let successors = block.explicit_successors();
    let [successor] = successors.as_slice() else {
        return None;
    };
    let last = block.insts.last()?;
    let [
        super::MachineOperand::Reg(MachineReg::Phys(reg)),
        super::MachineOperand::Block(target),
    ] = last.operands.as_slice()
    else {
        return None;
    };
    (last.opcode == super::MachineOpcode::Rv(super::RvOpcode::Jal)
        && *reg == super::target::ZERO
        && *target == *successor)
        .then_some(*successor)
}

#[derive(Debug, Clone, Copy)]
struct ConstantBreak {
    counted: CountedMachineLoop,
    block: MachineBlockId,
    branch_index: usize,
    continuation: MachineBlockId,
    limit: i32,
}

/// Converts an entry-tested `iv == C` break into an exact effective trip bound.
///
/// The break block must be the natural-loop header and may contain only the
/// constant materialization feeding the comparison.  Consequently skipping
/// iteration `C` also skips no earlier observable operation.  With a
/// zero-based unit induction, `min(bound, C)` is then exactly equivalent to
/// the early exit for every signed i32 bound.
fn normalize_constant_breaks(function: &mut MachineFunction) -> usize {
    let mut normalized = 0usize;
    while let Some(candidate) = find_constant_break(function) {
        if !apply_constant_break(function, candidate) {
            break;
        }
        normalized += 1;
    }
    normalized
}

fn find_constant_break(function: &MachineFunction) -> Option<ConstantBreak> {
    let Some(loop_info) = MachineLoopInfo::new(function) else {
        return None;
    };
    let summaries = summarize_machine_vregs(function);
    for natural in loop_info.loops() {
        let [latch] = natural.latches.as_slice() else {
            continue;
        };
        let Some((iv, _bound, _normal_exit)) =
            parse_counted_latch(function, *latch, natural.header)
        else {
            continue;
        };
        let Some(header) = function.blocks.get(natural.header) else {
            continue;
        };
        let Some(branch_index) = header.insts.len().checked_sub(2) else {
            continue;
        };
        let branch_location = MachineInstLocation {
            block: natural.header,
            index: branch_index,
        };
        let Some((opcode, lhs, rhs, branch_target)) =
            parse_equality_branch(&header.insts[branch_index])
        else {
            continue;
        };
        let Some(jump_target) = header.insts.get(branch_index + 1).and_then(parse_zero_jump) else {
            continue;
        };
        let (continuation, break_exit) = match opcode {
            super::RvOpcode::Beq
                if !natural.blocks.contains(&branch_target)
                    && natural.blocks.contains(&jump_target) =>
            {
                (jump_target, branch_target)
            }
            super::RvOpcode::Bne
                if natural.blocks.contains(&branch_target)
                    && !natural.blocks.contains(&jump_target) =>
            {
                (branch_target, jump_target)
            }
            _ => continue,
        };
        let Some((other, limit)) = comparison_limit(function, &summaries, iv, lhs, rhs) else {
            continue;
        };
        if limit < 0
            || header.insts[..branch_index]
                .iter()
                .enumerate()
                .any(|(index, _)| {
                    Some(MachineInstLocation {
                        block: natural.header,
                        index,
                    }) != other
                })
        {
            continue;
        }
        let Some(counted) =
            analyze_counted_machine_loop_region(function, natural, &[branch_location])
        else {
            continue;
        };
        if counted.iv != iv || counted.exit != break_exit || counted.latch_block != *latch {
            continue;
        }
        return Some(ConstantBreak {
            counted,
            block: natural.header,
            branch_index,
            continuation,
            limit,
        });
    }
    None
}

fn parse_counted_latch(
    function: &MachineFunction,
    latch: MachineBlockId,
    header: MachineBlockId,
) -> Option<(super::MachineVRegId, super::MachineVRegId, MachineBlockId)> {
    let block = function.blocks.get(latch)?;
    let branch_index = block.insts.len().checked_sub(2)?;
    let [
        super::MachineOperand::Reg(MachineReg::Virt(iv)),
        super::MachineOperand::Reg(MachineReg::Virt(bound)),
        super::MachineOperand::Block(target),
    ] = block.insts.get(branch_index)?.operands.as_slice()
    else {
        return None;
    };
    if block.insts[branch_index].opcode != super::MachineOpcode::Rv(super::RvOpcode::Blt)
        || *target != header
    {
        return None;
    }
    let exit = block
        .insts
        .get(branch_index + 1)
        .and_then(parse_zero_jump)?;
    Some((*iv, *bound, exit))
}

fn parse_equality_branch(
    inst: &super::MachineInst,
) -> Option<(super::RvOpcode, MachineReg, MachineReg, MachineBlockId)> {
    let opcode = match inst.opcode {
        super::MachineOpcode::Rv(opcode @ (super::RvOpcode::Beq | super::RvOpcode::Bne)) => opcode,
        _ => return None,
    };
    let [
        super::MachineOperand::Reg(lhs),
        super::MachineOperand::Reg(rhs),
        super::MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (inst.implicit_uses.is_empty() && inst.implicit_defs.is_empty())
        .then_some((opcode, *lhs, *rhs, *target))
}

fn comparison_limit(
    function: &MachineFunction,
    summaries: &BTreeMap<u32, super::liveness::MachineVRegSummary>,
    iv: super::MachineVRegId,
    lhs: MachineReg,
    rhs: MachineReg,
) -> Option<(Option<MachineInstLocation>, i32)> {
    let other = match (lhs, rhs) {
        (MachineReg::Virt(found), other) if found == iv => other,
        (other, MachineReg::Virt(found)) if found == iv => other,
        _ => return None,
    };
    match other {
        MachineReg::Phys(reg) if reg == super::target::ZERO => Some((None, 0)),
        MachineReg::Virt(value_reg) => {
            let summary = summaries.get(&value_reg.raw())?;
            let [definition] = summary.defs.as_slice() else {
                return None;
            };
            let [_use_location] = summary.uses.as_slice() else {
                return None;
            };
            let inst = function
                .blocks
                .get(definition.block)?
                .insts
                .get(definition.index)?;
            let [
                super::MachineOperand::Reg(MachineReg::Virt(destination)),
                super::MachineOperand::Imm(constant),
            ] = inst.operands.as_slice()
            else {
                return None;
            };
            if inst.opcode != super::MachineOpcode::Pseudo(super::PseudoOpcode::LoadImm)
                || *destination != value_reg
            {
                return None;
            }
            Some((Some(*definition), i32::try_from(*constant).ok()?))
        }
        MachineReg::Phys(_) => None,
    }
}

fn apply_constant_break(function: &mut MachineFunction, candidate: ConstantBreak) -> bool {
    if candidate.block == candidate.counted.latch_block
        || function
            .blocks
            .get(candidate.counted.preheader)
            .and_then(|block| block.insts.get(candidate.counted.preheader_guard.index))
            .and_then(|inst| inst.operands.get(1))
            .is_none()
        || function
            .blocks
            .get(candidate.counted.latch_block)
            .and_then(|block| block.insts.get(candidate.counted.bottom_branch.index))
            .and_then(|inst| inst.operands.get(1))
            .is_none()
        || function
            .blocks
            .get(candidate.block)
            .is_none_or(|block| candidate.branch_index.checked_add(2) != Some(block.insts.len()))
    {
        return false;
    }
    let ty = Some(crate::mir::MirType::I32);
    let limit = function.add_vreg(
        super::RegClass::Int,
        ty,
        Some("modulo.break.limit".to_string()),
    );
    let choose_original = function.add_vreg(
        super::RegClass::Int,
        ty,
        Some("modulo.break.lt".to_string()),
    );
    let mask = function.add_vreg(
        super::RegClass::Int,
        ty,
        Some("modulo.break.mask".to_string()),
    );
    let delta = function.add_vreg(
        super::RegClass::Int,
        ty,
        Some("modulo.break.delta".to_string()),
    );
    let selected = function.add_vreg(
        super::RegClass::Int,
        ty,
        Some("modulo.break.selected".to_string()),
    );
    let effective = function.add_vreg(
        super::RegClass::Int,
        ty,
        Some("modulo.break.bound".to_string()),
    );
    let setup = vec![
        load_imm(limit, i64::from(candidate.limit)),
        super::MachineInst::new(
            super::MachineOpcode::Rv(super::RvOpcode::Slt),
            vec![
                super::MachineOperand::reg(MachineReg::virt(choose_original)),
                super::MachineOperand::reg(MachineReg::virt(candidate.counted.bound)),
                super::MachineOperand::reg(MachineReg::virt(limit)),
            ],
        ),
        super::MachineInst::new(
            super::MachineOpcode::Rv(super::RvOpcode::Sub),
            vec![
                super::MachineOperand::reg(MachineReg::virt(mask)),
                super::MachineOperand::reg(MachineReg::phys(super::target::ZERO)),
                super::MachineOperand::reg(MachineReg::virt(choose_original)),
            ],
        ),
        super::MachineInst::new(
            super::MachineOpcode::Rv(super::RvOpcode::Xor),
            vec![
                super::MachineOperand::reg(MachineReg::virt(delta)),
                super::MachineOperand::reg(MachineReg::virt(candidate.counted.bound)),
                super::MachineOperand::reg(MachineReg::virt(limit)),
            ],
        ),
        super::MachineInst::new(
            super::MachineOpcode::Rv(super::RvOpcode::And),
            vec![
                super::MachineOperand::reg(MachineReg::virt(selected)),
                super::MachineOperand::reg(MachineReg::virt(delta)),
                super::MachineOperand::reg(MachineReg::virt(mask)),
            ],
        ),
        super::MachineInst::new(
            super::MachineOpcode::Rv(super::RvOpcode::Xor),
            vec![
                super::MachineOperand::reg(MachineReg::virt(effective)),
                super::MachineOperand::reg(MachineReg::virt(limit)),
                super::MachineOperand::reg(MachineReg::virt(selected)),
            ],
        ),
    ];

    let Some(preheader) = function.blocks.get_mut(candidate.counted.preheader) else {
        return false;
    };
    let Some(guard) = preheader
        .insts
        .get_mut(candidate.counted.preheader_guard.index)
    else {
        return false;
    };
    let Some(bound_operand) = guard.operands.get_mut(1) else {
        return false;
    };
    *bound_operand = super::MachineOperand::reg(MachineReg::virt(effective));
    preheader.insts.splice(
        candidate.counted.preheader_guard.index..candidate.counted.preheader_guard.index,
        setup,
    );

    let Some(latch) = function.blocks.get_mut(candidate.counted.latch_block) else {
        return false;
    };
    let Some(branch) = latch.insts.get_mut(candidate.counted.bottom_branch.index) else {
        return false;
    };
    let Some(bound_operand) = branch.operands.get_mut(1) else {
        return false;
    };
    *bound_operand = super::MachineOperand::reg(MachineReg::virt(effective));

    let Some(block) = function.blocks.get_mut(candidate.block) else {
        return false;
    };
    if candidate.branch_index + 2 != block.insts.len() {
        return false;
    }
    block.insts.clear();
    block.insts.push(zero_jump(candidate.continuation));
    true
}

fn parse_zero_jump(inst: &super::MachineInst) -> Option<MachineBlockId> {
    let [
        super::MachineOperand::Reg(MachineReg::Phys(reg)),
        super::MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (inst.opcode == super::MachineOpcode::Rv(super::RvOpcode::Jal)
        && *reg == super::target::ZERO
        && inst.implicit_uses.is_empty()
        && inst.implicit_defs.is_empty())
    .then_some(*target)
}

fn modulo_opcode_is_legal(inst: &super::MachineInst) -> bool {
    match inst.opcode {
        super::MachineOpcode::Rv(opcode) => match opcode.extension() {
            super::RvExtension::I => {
                matches!(
                    opcode.profile(),
                    super::OperandProfile::R { .. }
                        | super::OperandProfile::I { .. }
                        | super::OperandProfile::Unary { .. }
                        | super::OperandProfile::U { .. }
                        | super::OperandProfile::Load { .. }
                        | super::OperandProfile::Store { .. }
                ) && opcode != super::RvOpcode::Auipc
                    && !inst.is_branch()
            }
            super::RvExtension::M => {
                matches!(opcode.profile(), super::OperandProfile::R { .. })
            }
            super::RvExtension::A
            | super::RvExtension::F
            | super::RvExtension::D
            | super::RvExtension::Zicsr
            | super::RvExtension::Zifencei
            | super::RvExtension::V => false,
        },
        super::MachineOpcode::Pseudo(
            super::PseudoOpcode::Copy
            | super::PseudoOpcode::LoadImm
            | super::PseudoOpcode::FrameAddress
            | super::PseudoOpcode::ParallelCopy,
        ) => true,
        super::MachineOpcode::Pseudo(_) => false,
    }
}

fn loop_carried_register_seeds_are_live_in(
    function: &MachineFunction,
    counted: &CountedMachineLoop,
    dag: &ScheduleDag,
) -> bool {
    let liveness = super::analyze_machine_liveness(function);
    let Some(block_liveness) = liveness.block_liveness.get(&counted.loop_block.raw()) else {
        return false;
    };
    dag.edges.iter().all(|edge| {
        if edge.kind != SchedEdgeKind::Data || edge.iteration_distance == 0 {
            return true;
        }
        matches!(
            edge.reason,
            SchedEdgeReason::Register(MachineReg::Virt(vreg))
                if edge.iteration_distance == 1 && block_liveness.live_in.contains(&vreg.raw())
        )
    })
}

fn collect_loop_live_outs(
    function: &MachineFunction,
    counted: &CountedMachineLoop,
    body: &[super::MachineInst],
) -> Option<Vec<ModuloLiveOut>> {
    let liveness = super::analyze_machine_liveness(function);
    let exit_live_in = &liveness.block_liveness.get(&counted.exit.raw())?.live_in;
    let mut reaching_definitions = BTreeMap::new();
    for (source_node, inst) in body.iter().enumerate() {
        for access in collect_inst_accesses(inst) {
            let MachineRegAccess::Def(vreg) = access else {
                continue;
            };
            if exit_live_in.contains(&vreg.raw()) {
                // The admitted body is straight-line, so its last static
                // definition is also the definition reaching the loop exit.
                reaching_definitions.insert(
                    vreg.raw(),
                    ModuloLiveOut {
                        source_node,
                        register: vreg,
                    },
                );
            }
        }
    }
    Some(reaching_definitions.into_values().collect())
}

fn estimated_serial_cycles(dag: &ScheduleDag) -> Option<u32> {
    // PERF: This is an admission ceiling, not a hardware prediction. A
    // candidate that cannot find an II below the sum of its calibrated
    // per-instruction latency/occupancy cannot beat the rolled serial loop.
    dag.nodes.iter().try_fold(0u32, |cycles, node| {
        let resource_cycles = node
            .class
            .resources
            .iter()
            .map(|usage| usage.cycles)
            .max()
            .map_or(0, |cycles| cycles);
        cycles.checked_add(
            node.class
                .latency
                .max(node.class.micro_ops)
                .max(resource_cycles)
                .max(1),
        )
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ModuloScheduleError {
    InvalidDag(ScheduleDagError),
    InvalidModel,
    UnschedulableDistanceZeroCycle,
    InvalidInitiationInterval,
    MissingResourceCapacity(SchedResource),
    ResourceConflict { resource: SchedResource, slot: u32 },
    IssueConflict { slot: u32 },
    SearchBudgetExhausted,
    NoSchedule,
}

impl From<ScheduleDagError> for ModuloScheduleError {
    fn from(error: ScheduleDagError) -> Self {
        Self::InvalidDag(error)
    }
}

pub(crate) fn minimum_initiation_interval(
    dag: &ScheduleDag,
    model: &MachineSchedModel,
) -> Result<ModuloInitiationInterval, ModuloScheduleError> {
    dag.verify()?;
    model
        .validate()
        .map_err(|_| ModuloScheduleError::InvalidModel)?;
    let recurrence = recurrence_mii(dag)?;
    let resources = resource_mii(dag, model)?;
    Ok(ModuloInitiationInterval {
        recurrence,
        resources,
        minimum: recurrence.max(resources).max(1),
    })
}

fn recurrence_mii(dag: &ScheduleDag) -> Result<u32, ModuloScheduleError> {
    if !dag.edges.iter().any(|edge| edge.iteration_distance != 0) {
        return Ok(1);
    }
    let upper = dag
        .edges
        .iter()
        .try_fold(0u64, |sum, edge| sum.checked_add(u64::from(edge.latency)))
        .ok_or(ModuloScheduleError::UnschedulableDistanceZeroCycle)?
        .max(1);
    let upper =
        u32::try_from(upper).map_err(|_| ModuloScheduleError::UnschedulableDistanceZeroCycle)?;
    if has_positive_cycle(dag.nodes.len(), &dag.edges, upper) {
        return Err(ModuloScheduleError::UnschedulableDistanceZeroCycle);
    }
    let mut low = 1u32;
    let mut high = upper;
    while low < high {
        let middle = low + (high - low) / 2;
        if has_positive_cycle(dag.nodes.len(), &dag.edges, middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    Ok(low)
}

fn resource_mii(dag: &ScheduleDag, model: &MachineSchedModel) -> Result<u32, ModuloScheduleError> {
    let total_micro_ops = dag.nodes.iter().try_fold(0u64, |sum, node| {
        sum.checked_add(u64::from(node.class.micro_ops))
    });
    let Some(total_micro_ops) = total_micro_ops else {
        return Err(ModuloScheduleError::InvalidModel);
    };
    let mut result = ceil_div(total_micro_ops, u64::from(model.issue_width()));
    let mut resource_cycles = BTreeMap::<SchedResource, u64>::new();
    for node in &dag.nodes {
        for usage in &node.class.resources {
            let entry = resource_cycles.entry(usage.resource).or_default();
            *entry = entry
                .checked_add(u64::from(usage.cycles))
                .ok_or(ModuloScheduleError::InvalidModel)?;
        }
    }
    for (resource, cycles) in resource_cycles {
        let capacity = model
            .resource_capacity(resource)
            .ok_or(ModuloScheduleError::MissingResourceCapacity(resource))?;
        result = result.max(ceil_div(cycles, u64::from(capacity)));
    }
    u32::try_from(result.max(1)).map_err(|_| ModuloScheduleError::InvalidModel)
}

fn ceil_div(numerator: u64, denominator: u64) -> u64 {
    numerator / denominator + u64::from(numerator % denominator != 0)
}

fn has_positive_cycle(node_count: usize, edges: &[SchedEdge], ii: u32) -> bool {
    let mut distances = vec![0i128; node_count];
    for iteration in 0..node_count {
        let mut changed = false;
        for edge in edges {
            let weight =
                i128::from(edge.latency) - i128::from(ii) * i128::from(edge.iteration_distance);
            let candidate = distances[edge.source.0] + weight;
            if candidate > distances[edge.sink.0] {
                distances[edge.sink.0] = candidate;
                changed = true;
                if iteration + 1 == node_count {
                    return true;
                }
            }
        }
        if !changed {
            return false;
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModuloReservationTable {
    ii: u32,
    issue: Vec<u32>,
    resources: BTreeMap<SchedResource, Vec<u32>>,
}

impl ModuloReservationTable {
    pub(crate) fn new(ii: u32, model: &MachineSchedModel) -> Result<Self, ModuloScheduleError> {
        if ii == 0 {
            return Err(ModuloScheduleError::InvalidInitiationInterval);
        }
        model
            .validate()
            .map_err(|_| ModuloScheduleError::InvalidModel)?;
        let slots = usize::try_from(ii).map_err(|_| ModuloScheduleError::InvalidModel)?;
        Ok(Self {
            ii,
            issue: vec![0; slots],
            resources: BTreeMap::new(),
        })
    }

    pub(crate) fn reserve(
        &mut self,
        cycle: i64,
        class: &InstructionSchedClass,
        model: &MachineSchedModel,
    ) -> Result<(), ModuloScheduleError> {
        let issue_slot = self.slot(cycle)?;
        let next_issue = self.issue[issue_slot]
            .checked_add(class.micro_ops)
            .ok_or(ModuloScheduleError::InvalidModel)?;
        if next_issue > model.issue_width() {
            return Err(ModuloScheduleError::IssueConflict {
                slot: u32::try_from(issue_slot).map_err(|_| ModuloScheduleError::InvalidModel)?,
            });
        }
        let mut pending_resources = BTreeMap::<(SchedResource, usize), u32>::new();
        for usage in &class.resources {
            let capacity = model
                .resource_capacity(usage.resource)
                .ok_or(ModuloScheduleError::MissingResourceCapacity(usage.resource))?;
            for offset in 0..usage.cycles {
                let slot = self.slot(cycle + i64::from(offset))?;
                let occupied = self
                    .resources
                    .get(&usage.resource)
                    .and_then(|slots| slots.get(slot))
                    .copied()
                    .map_or(0, |occupied| occupied);
                let pending = pending_resources.entry((usage.resource, slot)).or_default();
                *pending = pending
                    .checked_add(1)
                    .ok_or(ModuloScheduleError::InvalidModel)?;
                if occupied
                    .checked_add(*pending)
                    .ok_or(ModuloScheduleError::InvalidModel)?
                    > capacity
                {
                    return Err(ModuloScheduleError::ResourceConflict {
                        resource: usage.resource,
                        slot: u32::try_from(slot).map_err(|_| ModuloScheduleError::InvalidModel)?,
                    });
                }
            }
        }
        self.issue[issue_slot] = next_issue;
        for ((resource, slot), count) in pending_resources {
            let slots = self
                .resources
                .entry(resource)
                .or_insert_with(|| vec![0; self.issue.len()]);
            slots[slot] += count;
        }
        Ok(())
    }

    fn slot(&self, cycle: i64) -> Result<usize, ModuloScheduleError> {
        let modulo = cycle.rem_euclid(i64::from(self.ii));
        usize::try_from(modulo).map_err(|_| ModuloScheduleError::InvalidModel)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModuloSchedule {
    pub(crate) initiation_interval: u32,
    pub(crate) cycles: Vec<i64>,
}

impl ModuloSchedule {
    pub(crate) fn verify(
        &self,
        dag: &ScheduleDag,
        model: &MachineSchedModel,
    ) -> Result<(), ModuloScheduleError> {
        if self.initiation_interval == 0 || self.cycles.len() != dag.nodes.len() {
            return Err(ModuloScheduleError::InvalidInitiationInterval);
        }
        for edge in &dag.edges {
            let source = self.cycles[edge.source.0];
            let sink = self.cycles[edge.sink.0];
            let required = i64::from(edge.latency)
                - i64::from(self.initiation_interval) * i64::from(edge.iteration_distance);
            if sink - source < required {
                return Err(ModuloScheduleError::InvalidDag(
                    ScheduleDagError::IncompleteDependences,
                ));
            }
        }
        let mut table = ModuloReservationTable::new(self.initiation_interval, model)?;
        let mut scheduled = (0..dag.nodes.len()).collect::<Vec<_>>();
        scheduled.sort_by_key(|node| (self.cycles[*node], *node));
        for node in scheduled {
            table.reserve(self.cycles[node], &dag.nodes[node].class, model)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn cycle(&self, node: super::schedule_dag::SchedNodeId) -> Option<i64> {
        self.cycles.get(node.0).copied()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModuloSearchBudget {
    pub(crate) max_states: u64,
}

#[cfg(test)]
pub(crate) fn find_modulo_schedule(
    dag: &ScheduleDag,
    model: &MachineSchedModel,
    initiation_interval: u32,
    budget: ModuloSearchBudget,
) -> Result<ModuloSchedule, ModuloScheduleError> {
    find_modulo_schedules(dag, model, initiation_interval, budget)?
        .into_iter()
        .next()
        .ok_or(ModuloScheduleError::NoSchedule)
}

fn find_modulo_schedules(
    dag: &ScheduleDag,
    model: &MachineSchedModel,
    initiation_interval: u32,
    budget: ModuloSearchBudget,
) -> Result<Vec<ModuloSchedule>, ModuloScheduleError> {
    let swing =
        super::swing_modulo::find_swing_modulo_schedules(dag, model, initiation_interval, budget);
    let mut swing_failure = None;
    let mut schedules = match swing {
        Ok(schedules) => schedules,
        Err(
            error @ (ModuloScheduleError::NoSchedule | ModuloScheduleError::SearchBudgetExhausted),
        ) => {
            swing_failure = Some(error);
            Vec::new()
        }
        Err(error) => return Err(error),
    };

    // The slot enumerator remains a bounded completeness fallback for small
    // graphs.  It is deliberately not the primary planner: recurrence/SCC
    // priority and bidirectional placement come from the Swing implementation.
    if dag.nodes.len() <= 12 {
        match exact_find_modulo_schedule(dag, model, initiation_interval, budget) {
            Ok(schedule) if !schedules.iter().any(|existing| existing == &schedule) => {
                schedules.push(schedule);
            }
            Ok(_) | Err(ModuloScheduleError::NoSchedule) => {}
            Err(ModuloScheduleError::SearchBudgetExhausted) if !schedules.is_empty() => {}
            Err(error) => return Err(error),
        }
    }
    if schedules.is_empty() {
        return Err(swing_failure.unwrap_or(ModuloScheduleError::NoSchedule));
    }
    schedules.sort_by_key(|schedule| {
        (
            schedule.cycles.iter().copied().max().unwrap_or(0),
            schedule.cycles.clone(),
        )
    });
    schedules.truncate(MAX_MODULO_SCHEDULE_CANDIDATES);
    Ok(schedules)
}

fn exact_find_modulo_schedule(
    dag: &ScheduleDag,
    model: &MachineSchedModel,
    initiation_interval: u32,
    budget: ModuloSearchBudget,
) -> Result<ModuloSchedule, ModuloScheduleError> {
    dag.verify()?;
    if initiation_interval == 0 || budget.max_states == 0 {
        return Err(ModuloScheduleError::InvalidInitiationInterval);
    }
    let table = ModuloReservationTable::new(initiation_interval, model)?;
    let mut node_order = (0..dag.nodes.len()).collect::<Vec<_>>();
    node_order.sort_by_key(|node| {
        let recurrence_edges = dag
            .edges
            .iter()
            .filter(|edge| {
                edge.iteration_distance != 0 && (edge.source.0 == *node || edge.sink.0 == *node)
            })
            .count();
        let all_edges = dag
            .edges
            .iter()
            .filter(|edge| edge.source.0 == *node || edge.sink.0 == *node)
            .count();
        (
            std::cmp::Reverse(recurrence_edges),
            std::cmp::Reverse(all_edges),
            std::cmp::Reverse(dag.nodes[*node].class.latency),
            *node,
        )
    });
    let mut slots = vec![None; dag.nodes.len()];
    let mut states = 0u64;
    match search_slots(
        dag,
        model,
        initiation_interval,
        budget,
        &node_order,
        0,
        &mut slots,
        table,
        &mut states,
    )? {
        Some(schedule) => Ok(schedule),
        None => Err(ModuloScheduleError::NoSchedule),
    }
}

#[allow(clippy::too_many_arguments)]
fn search_slots(
    dag: &ScheduleDag,
    model: &MachineSchedModel,
    ii: u32,
    budget: ModuloSearchBudget,
    node_order: &[usize],
    depth: usize,
    slots: &mut [Option<u32>],
    table: ModuloReservationTable,
    states: &mut u64,
) -> Result<Option<ModuloSchedule>, ModuloScheduleError> {
    if depth == node_order.len() {
        let concrete_slots = slots
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or(ModuloScheduleError::NoSchedule)?;
        let Some(cycles) = solve_stage_offsets(dag, ii, &concrete_slots)? else {
            return Ok(None);
        };
        let schedule = ModuloSchedule {
            initiation_interval: ii,
            cycles,
        };
        schedule.verify(dag, model)?;
        return Ok(Some(schedule));
    }

    let node = node_order[depth];
    for slot in 0..ii {
        *states = states
            .checked_add(1)
            .ok_or(ModuloScheduleError::SearchBudgetExhausted)?;
        if *states > budget.max_states {
            return Err(ModuloScheduleError::SearchBudgetExhausted);
        }
        let mut next_table = table.clone();
        match next_table.reserve(i64::from(slot), &dag.nodes[node].class, model) {
            Ok(()) => {}
            Err(
                ModuloScheduleError::IssueConflict { .. }
                | ModuloScheduleError::ResourceConflict { .. },
            ) => continue,
            Err(error) => return Err(error),
        }
        slots[node] = Some(slot);
        if let Some(schedule) = search_slots(
            dag,
            model,
            ii,
            budget,
            node_order,
            depth + 1,
            slots,
            next_table,
            states,
        )? {
            return Ok(Some(schedule));
        }
        slots[node] = None;
    }
    Ok(None)
}

fn solve_stage_offsets(
    dag: &ScheduleDag,
    ii: u32,
    slots: &[u32],
) -> Result<Option<Vec<i64>>, ModuloScheduleError> {
    let mut stages = vec![0i128; dag.nodes.len()];
    for iteration in 0..dag.nodes.len() {
        let mut changed = false;
        for edge in &dag.edges {
            let slot_delta = i128::from(slots[edge.sink.0]) - i128::from(slots[edge.source.0]);
            let residual = i128::from(edge.latency)
                - i128::from(ii) * i128::from(edge.iteration_distance)
                - slot_delta;
            let required_stage_delta = ceil_div_signed(residual, i128::from(ii));
            let candidate = stages[edge.source.0] + required_stage_delta;
            if candidate > stages[edge.sink.0] {
                stages[edge.sink.0] = candidate;
                changed = true;
                if iteration + 1 == dag.nodes.len() {
                    return Ok(None);
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut cycles = Vec::with_capacity(stages.len());
    for (node, stage) in stages.into_iter().enumerate() {
        let cycle = stage
            .checked_mul(i128::from(ii))
            .and_then(|value| value.checked_add(i128::from(slots[node])))
            .ok_or(ModuloScheduleError::InvalidModel)?;
        cycles.push(i64::try_from(cycle).map_err(|_| ModuloScheduleError::InvalidModel)?);
    }
    Ok(Some(cycles))
}

fn ceil_div_signed(numerator: i128, denominator: i128) -> i128 {
    -((-numerator).div_euclid(denominator))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ModuloPipelineStats {
    pub(crate) eligibility: ModuloEligibilityStats,
    pub(crate) loops_pipelined: usize,
    pub(crate) prologue_blocks: usize,
    pub(crate) kernel_blocks: usize,
    pub(crate) epilogue_blocks: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpansionPhase {
    Prologue { step: u32 },
    Kernel,
    Epilogue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PipelineRegisterBank {
    source_node: usize,
    original: super::MachineVRegId,
    versions: Vec<super::MachineVRegId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LiveOutRestore {
    original: super::MachineVRegId,
    pipeline: super::MachineVRegId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExpansionRecord {
    scalar_loop: MachineBlockId,
    preheader: MachineBlockId,
    exit: MachineBlockId,
    prologue: MachineBlockId,
    kernel: MachineBlockId,
    epilogue: MachineBlockId,
    fixed_instances_per_node: Vec<u32>,
    expected_fixed_instances: u32,
    live_out_restores: Vec<LiveOutRestore>,
}

#[cfg(test)]
pub(crate) fn pipeline_modulo_loops(
    function: &mut MachineFunction,
    model: &MachineSchedModel,
    budget: ModuloSearchBudget,
) -> Result<ModuloPipelineStats, CompileError> {
    let (mut candidates, stats) = pipeline_modulo_loop_candidates(function, model, budget)?;
    if let Some(candidate) = candidates.drain(..).next() {
        *function = candidate;
    }
    Ok(stats)
}

/// Expands every retained schedule on an isolated clone.
///
/// The caller owns post-expansion instruction scheduling and real register
/// allocation, so this function deliberately returns virtual-register
/// candidates instead of committing the first feasible modulo schedule.
pub(crate) fn pipeline_modulo_loop_candidates(
    function: &MachineFunction,
    model: &MachineSchedModel,
    budget: ModuloSearchBudget,
) -> Result<(Vec<MachineFunction>, ModuloPipelineStats), CompileError> {
    let mut normalized = function.clone();
    let normalized_constant_breaks = normalize_constant_breaks(&mut normalized);
    let (plans, mut eligibility) = analyze_modulo_loops(&normalized, model, budget);
    eligibility.normalized_constant_breaks = normalized_constant_breaks;
    let mut stats = ModuloPipelineStats {
        eligibility,
        ..ModuloPipelineStats::default()
    };
    if plans.is_empty() {
        return Ok((Vec::new(), stats));
    }
    let mut candidates = vec![normalized];
    for plan in plans {
        if !plan.codegen_permitted {
            continue;
        }
        let mut expanded = Vec::new();
        for baseline in &candidates {
            for schedule in plan
                .schedule_candidates
                .iter()
                .take(MAX_MODULO_SCHEDULE_CANDIDATES)
            {
                let mut candidate = baseline.clone();
                let mut scheduled_plan = plan.clone();
                scheduled_plan.schedule = schedule.clone();
                let record = expand_modulo_plan(&mut candidate, &scheduled_plan, model).map_err(
                    |message| {
                        CompileError::new(format!(
                            "failed to expand modulo loop block {}: {message}",
                            plan.loop_block.raw()
                        ))
                    },
                )?;
                verify_expansion(&candidate, &record).map_err(|message| {
                    CompileError::new(format!(
                        "invalid modulo loop expansion for block {}: {message}",
                        plan.loop_block.raw()
                    ))
                })?;
                super::verify_machine_function(&candidate)?;
                expanded.push(candidate);
                if expanded.len() == MAX_MODULO_SCHEDULE_CANDIDATES {
                    break;
                }
            }
            if expanded.len() == MAX_MODULO_SCHEDULE_CANDIDATES {
                break;
            }
        }
        if expanded.is_empty() {
            return Err(CompileError::new(format!(
                "modulo loop block {} had no expandable schedule candidate",
                plan.loop_block.raw()
            )));
        }
        candidates = expanded;
        stats.loops_pipelined += 1;
        stats.prologue_blocks += 1;
        stats.kernel_blocks += 1;
        stats.epilogue_blocks += 1;
    }
    Ok((candidates, stats))
}

fn expand_modulo_plan(
    function: &mut MachineFunction,
    plan: &ModuloLoopPlan,
    model: &MachineSchedModel,
) -> Result<ExpansionRecord, &'static str> {
    plan.schedule
        .verify(&plan.dag, model)
        .map_err(|_| "schedule verification failed")?;
    let stages = schedule_stages(&plan.schedule)?;
    let maximum_stage = stages.iter().copied().max().ok_or("empty schedule")?;
    if maximum_stage == 0 {
        return Err("schedule does not overlap iterations");
    }
    let body = plan
        .body_locations
        .iter()
        .map(|location| {
            function
                .blocks
                .get(location.block)
                .ok_or("missing scalar loop block")?
                .insts
                .get(location.index)
                .cloned()
                .ok_or("invalid body index")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if body.len() != plan.dag.nodes.len() {
        return Err("DAG/body size mismatch");
    }
    let banks = allocate_pipeline_banks(
        function,
        &body,
        &plan.dag,
        &stages,
        maximum_stage,
        &plan.live_outs,
    )?;
    let threshold = maximum_stage
        .checked_add(1)
        .ok_or("pipeline depth overflow")?;
    if threshold > i32::MAX as u32 {
        return Err("pipeline depth exceeds the signed i32 trip-count domain");
    }
    let counter = function.add_vreg(
        super::RegClass::Int,
        Some(crate::mir::MirType::I32),
        Some("modulo.kernel.counter".to_string()),
    );
    let short_limit = function.add_vreg(
        super::RegClass::Int,
        Some(crate::mir::MirType::I32),
        Some("modulo.short.limit".to_string()),
    );
    let prologue =
        function.append_block(Some(format!("modulo.prologue.{}", plan.loop_block.raw())));
    let kernel = function.append_block(Some(format!("modulo.kernel.{}", plan.loop_block.raw())));
    let epilogue =
        function.append_block(Some(format!("modulo.epilogue.{}", plan.loop_block.raw())));

    rewrite_preheader(function, plan, prologue, short_limit, threshold)?;

    let mut fixed_instances_per_node = vec![0u32; body.len()];
    let mut prologue_insts = Vec::new();
    for step in 0..=maximum_stage {
        append_pipeline_shift(&mut prologue_insts, &banks, &stages, Some(step));
        for node in scheduled_nodes_for_step(plan, &stages, |stage| stage <= step) {
            prologue_insts.push(rewrite_scheduled_inst(
                &body[node],
                node,
                &plan.dag,
                &stages,
                &banks,
                ExpansionPhase::Prologue { step },
            )?);
            fixed_instances_per_node[node] = fixed_instances_per_node[node]
                .checked_add(1)
                .ok_or("instance count overflow")?;
        }
    }
    prologue_insts.push(load_imm(counter, i64::from(threshold)));
    prologue_insts.push(zero_jump(kernel));

    let mut kernel_insts = Vec::new();
    append_pipeline_shift(&mut kernel_insts, &banks, &stages, None);
    for node in scheduled_nodes_for_step(plan, &stages, |_| true) {
        kernel_insts.push(rewrite_scheduled_inst(
            &body[node],
            node,
            &plan.dag,
            &stages,
            &banks,
            ExpansionPhase::Kernel,
        )?);
    }
    kernel_insts.push(super::MachineInst::new(
        super::MachineOpcode::Rv(super::RvOpcode::Addiw),
        vec![
            super::MachineOperand::reg(MachineReg::virt(counter)),
            super::MachineOperand::reg(MachineReg::virt(counter)),
            super::MachineOperand::imm(1),
        ],
    ));
    kernel_insts.push(super::MachineInst::new(
        super::MachineOpcode::Rv(super::RvOpcode::Blt),
        vec![
            super::MachineOperand::reg(MachineReg::virt(counter)),
            super::MachineOperand::reg(MachineReg::virt(plan.counted.bound)),
            super::MachineOperand::block(kernel),
        ],
    ));
    kernel_insts.push(zero_jump(epilogue));

    let mut epilogue_insts = Vec::new();
    for drain_step in 0..maximum_stage {
        append_pipeline_shift(&mut epilogue_insts, &banks, &stages, None);
        for node in scheduled_nodes_for_step(plan, &stages, |stage| stage > drain_step) {
            epilogue_insts.push(rewrite_scheduled_inst(
                &body[node],
                node,
                &plan.dag,
                &stages,
                &banks,
                ExpansionPhase::Epilogue,
            )?);
            fixed_instances_per_node[node] = fixed_instances_per_node[node]
                .checked_add(1)
                .ok_or("instance count overflow")?;
        }
    }
    let live_out_restores = append_live_out_restores(
        &mut epilogue_insts,
        &plan.live_outs,
        &stages,
        maximum_stage,
        &banks,
    )?;
    epilogue_insts.push(zero_jump(plan.exit));

    function
        .blocks
        .get_mut(prologue)
        .ok_or("missing prologue")?
        .insts = prologue_insts;
    function
        .blocks
        .get_mut(kernel)
        .ok_or("missing kernel")?
        .insts = kernel_insts;
    function
        .blocks
        .get_mut(epilogue)
        .ok_or("missing epilogue")?
        .insts = epilogue_insts;
    if !function.lock_block_schedule(prologue)
        || !function.lock_block_schedule(kernel)
        || !function.lock_block_schedule(epilogue)
    {
        return Err("failed to lock generated schedule");
    }
    Ok(ExpansionRecord {
        scalar_loop: plan.loop_block,
        preheader: plan.preheader,
        exit: plan.exit,
        prologue,
        kernel,
        epilogue,
        fixed_instances_per_node,
        expected_fixed_instances: threshold,
        live_out_restores,
    })
}

fn schedule_stages(schedule: &ModuloSchedule) -> Result<Vec<u32>, &'static str> {
    schedule
        .cycles
        .iter()
        .map(|cycle| {
            if *cycle < 0 {
                return Err("negative schedule cycle");
            }
            let stage = *cycle / i64::from(schedule.initiation_interval);
            u32::try_from(stage).map_err(|_| "schedule stage overflow")
        })
        .collect()
}

fn allocate_pipeline_banks(
    function: &mut MachineFunction,
    body: &[super::MachineInst],
    dag: &ScheduleDag,
    stages: &[u32],
    maximum_stage: u32,
    live_outs: &[ModuloLiveOut],
) -> Result<Vec<PipelineRegisterBank>, &'static str> {
    let mut requirements = BTreeMap::<(usize, u32), (super::MachineVRegId, usize)>::new();
    for (node, inst) in body.iter().enumerate() {
        for access in collect_inst_accesses(inst) {
            let MachineRegAccess::Def(vreg) = access else {
                continue;
            };
            requirements.entry((node, vreg.raw())).or_insert((vreg, 0));
        }
    }
    for edge in dag
        .edges
        .iter()
        .filter(|edge| edge.kind == SchedEdgeKind::Data)
    {
        let SchedEdgeReason::Register(MachineReg::Virt(vreg)) = edge.reason else {
            return Err("physical loop-carried value cannot be renamed");
        };
        let age = i64::from(stages[edge.sink.0]) + i64::from(edge.iteration_distance)
            - i64::from(stages[edge.source.0]);
        let age = usize::try_from(age).map_err(|_| "negative pipeline value age")?;
        let Some((_, maximum_age)) = requirements.get_mut(&(edge.source.0, vreg.raw())) else {
            return Err("data edge source does not define its register");
        };
        *maximum_age = (*maximum_age).max(age);
    }
    for live_out in live_outs {
        let age = live_out_age(stages, maximum_stage, *live_out)?;
        let Some((_, maximum_age)) =
            requirements.get_mut(&(live_out.source_node, live_out.register.raw()))
        else {
            return Err("live-out source does not define its register");
        };
        *maximum_age = (*maximum_age).max(age);
    }
    let mut banks = Vec::with_capacity(requirements.len());
    for ((source_node, _), (original, maximum_age)) in requirements {
        let declaration = function
            .vregs
            .get(original)
            .cloned()
            .ok_or("missing pipeline register declaration")?;
        if declaration.bank != MachineRegBank::Scalar {
            return Err("non-scalar pipeline register");
        }
        let mut versions = Vec::with_capacity(maximum_age + 1);
        for age in 0..=maximum_age {
            versions.push(function.vregs.push(super::MachineVRegDecl {
                class: declaration.class,
                bank: declaration.bank,
                ty: declaration.ty,
                vector_lmul: declaration.vector_lmul,
                name: Some(format!(
                    "modulo.n{source_node}.v{}.age{age}",
                    original.raw()
                )),
            }));
        }
        banks.push(PipelineRegisterBank {
            source_node,
            original,
            versions,
        });
    }
    Ok(banks)
}

fn live_out_age(
    stages: &[u32],
    maximum_stage: u32,
    live_out: ModuloLiveOut,
) -> Result<usize, &'static str> {
    let source_stage = stages
        .get(live_out.source_node)
        .copied()
        .ok_or("missing live-out source stage")?;
    let age = maximum_stage
        .checked_sub(source_stage)
        .ok_or("live-out source exceeds the final pipeline stage")?;
    usize::try_from(age).map_err(|_| "live-out age overflow")
}

fn append_live_out_restores(
    out: &mut Vec<super::MachineInst>,
    live_outs: &[ModuloLiveOut],
    stages: &[u32],
    maximum_stage: u32,
    banks: &[PipelineRegisterBank],
) -> Result<Vec<LiveOutRestore>, &'static str> {
    let mut restores = Vec::with_capacity(live_outs.len());
    for live_out in live_outs {
        let age = live_out_age(stages, maximum_stage, *live_out)?;
        let pipeline = bank_version(banks, live_out.source_node, live_out.register, age)?;
        out.push(copy_register(live_out.register, pipeline));
        restores.push(LiveOutRestore {
            original: live_out.register,
            pipeline,
        });
    }
    Ok(restores)
}

fn rewrite_preheader(
    function: &mut MachineFunction,
    plan: &ModuloLoopPlan,
    prologue: MachineBlockId,
    short_limit: super::MachineVRegId,
    threshold: u32,
) -> Result<(), &'static str> {
    let preheader = function
        .blocks
        .get_mut(plan.preheader)
        .ok_or("missing preheader")?;
    if plan.counted.preheader_guard.block != plan.preheader
        || plan.counted.preheader_guard.index + 2 != preheader.insts.len()
    {
        return Err("unexpected preheader terminator layout");
    }
    let original_guard = preheader
        .insts
        .get(plan.counted.preheader_guard.index)
        .cloned()
        .ok_or("missing zero-trip guard")?;
    let mut rewritten = preheader.insts[..plan.counted.preheader_guard.index].to_vec();
    rewritten.push(load_imm(short_limit, i64::from(threshold)));
    rewritten.push(original_guard);
    rewritten.push(super::MachineInst::new(
        super::MachineOpcode::Rv(super::RvOpcode::Bge),
        vec![
            super::MachineOperand::reg(MachineReg::virt(short_limit)),
            super::MachineOperand::reg(MachineReg::virt(plan.counted.bound)),
            super::MachineOperand::block(plan.loop_block),
        ],
    ));
    rewritten.push(zero_jump(prologue));
    preheader.insts = rewritten;
    Ok(())
}

fn scheduled_nodes_for_step(
    plan: &ModuloLoopPlan,
    stages: &[u32],
    include: impl Fn(u32) -> bool,
) -> Vec<usize> {
    let mut nodes = (0..plan.dag.nodes.len())
        .filter(|node| include(stages[*node]))
        .collect::<Vec<_>>();
    nodes.sort_by_key(|node| {
        (
            plan.schedule.cycles[*node].rem_euclid(i64::from(plan.schedule.initiation_interval)),
            *node,
        )
    });
    nodes
}

fn append_pipeline_shift(
    out: &mut Vec<super::MachineInst>,
    banks: &[PipelineRegisterBank],
    stages: &[u32],
    prologue_step: Option<u32>,
) {
    let mut operands = Vec::new();
    for bank in banks {
        let maximum_age = match prologue_step {
            Some(step) => step
                .checked_sub(stages[bank.source_node])
                .and_then(|age| usize::try_from(age).ok())
                .map_or(0, |age| age.min(bank.versions.len().saturating_sub(1))),
            None => bank.versions.len().saturating_sub(1),
        };
        for age in 1..=maximum_age {
            operands.push(super::MachineOperand::reg(MachineReg::virt(
                bank.versions[age],
            )));
            operands.push(super::MachineOperand::reg(MachineReg::virt(
                bank.versions[age - 1],
            )));
        }
    }
    if !operands.is_empty() {
        out.push(super::MachineInst::new(
            super::MachineOpcode::Pseudo(super::PseudoOpcode::ParallelCopy),
            operands,
        ));
    }
}

fn rewrite_scheduled_inst(
    original: &super::MachineInst,
    node: usize,
    dag: &ScheduleDag,
    stages: &[u32],
    banks: &[PipelineRegisterBank],
    phase: ExpansionPhase,
) -> Result<super::MachineInst, &'static str> {
    let mut rewritten = original.clone();
    for (operand_index, role) in original.operand_roles() {
        let Some(super::MachineOperand::Reg(MachineReg::Virt(vreg))) =
            original.operands.get(operand_index)
        else {
            continue;
        };
        let replacement = match role {
            super::opcode::OperandRole::Def => bank_version(banks, node, *vreg, 0)?,
            super::opcode::OperandRole::Use => {
                let mut reaching = dag.edges.iter().filter(|edge| {
                    edge.kind == SchedEdgeKind::Data
                        && edge.sink.0 == node
                        && edge.reason == SchedEdgeReason::Register(MachineReg::Virt(*vreg))
                });
                let Some(edge) = reaching.next() else {
                    continue;
                };
                if reaching.next().is_some() {
                    return Err("multiple reaching data edges for one operand");
                }
                let logical_iteration = match phase {
                    ExpansionPhase::Prologue { step } => Some(
                        step.checked_sub(stages[node])
                            .ok_or("invalid prologue stage")?,
                    ),
                    ExpansionPhase::Kernel | ExpansionPhase::Epilogue => None,
                };
                if logical_iteration.is_some_and(|iteration| iteration < edge.iteration_distance) {
                    *vreg
                } else {
                    let age = i64::from(stages[node]) + i64::from(edge.iteration_distance)
                        - i64::from(stages[edge.source.0]);
                    let age = usize::try_from(age).map_err(|_| "negative pipeline use age")?;
                    bank_version(banks, edge.source.0, *vreg, age)?
                }
            }
        };
        let Some(operand) = rewritten.operands.get_mut(operand_index) else {
            return Err("missing rewritten operand");
        };
        *operand = super::MachineOperand::reg(MachineReg::virt(replacement));
    }
    Ok(rewritten)
}

fn bank_version(
    banks: &[PipelineRegisterBank],
    source_node: usize,
    original: super::MachineVRegId,
    age: usize,
) -> Result<super::MachineVRegId, &'static str> {
    banks
        .iter()
        .find(|bank| bank.source_node == source_node && bank.original == original)
        .and_then(|bank| bank.versions.get(age))
        .copied()
        .ok_or("missing pipeline register version")
}

fn load_imm(destination: super::MachineVRegId, value: i64) -> super::MachineInst {
    super::MachineInst::new(
        super::MachineOpcode::Pseudo(super::PseudoOpcode::LoadImm),
        vec![
            super::MachineOperand::reg(MachineReg::virt(destination)),
            super::MachineOperand::imm(value),
        ],
    )
}

fn copy_register(
    destination: super::MachineVRegId,
    source: super::MachineVRegId,
) -> super::MachineInst {
    super::MachineInst::new(
        super::MachineOpcode::Pseudo(super::PseudoOpcode::Copy),
        vec![
            super::MachineOperand::reg(MachineReg::virt(destination)),
            super::MachineOperand::reg(MachineReg::virt(source)),
        ],
    )
}

fn zero_jump(target: MachineBlockId) -> super::MachineInst {
    super::MachineInst::new(
        super::MachineOpcode::Rv(super::RvOpcode::Jal),
        vec![
            super::MachineOperand::reg(MachineReg::phys(super::target::ZERO)),
            super::MachineOperand::block(target),
        ],
    )
}

fn verify_expansion(
    function: &MachineFunction,
    record: &ExpansionRecord,
) -> Result<(), &'static str> {
    if record
        .fixed_instances_per_node
        .iter()
        .any(|instances| *instances != record.expected_fixed_instances)
    {
        return Err("prologue/epilogue instance count mismatch");
    }
    let preheader = function
        .blocks
        .get(record.preheader)
        .ok_or("missing preheader")?;
    let prologue = function
        .blocks
        .get(record.prologue)
        .ok_or("missing prologue")?;
    let kernel = function.blocks.get(record.kernel).ok_or("missing kernel")?;
    let epilogue = function
        .blocks
        .get(record.epilogue)
        .ok_or("missing epilogue")?;
    let Some(restore_start) = epilogue
        .insts
        .len()
        .checked_sub(record.live_out_restores.len().saturating_add(1))
    else {
        return Err("epilogue is missing live-out restores");
    };
    for (offset, restore) in record.live_out_restores.iter().enumerate() {
        let expected = copy_register(restore.original, restore.pipeline);
        if epilogue.insts.get(restore_start + offset) != Some(&expected) {
            return Err("epilogue live-out restore does not match the planned pipeline bank");
        }
    }
    if !preheader.has_explicit_successors(&[record.exit, record.scalar_loop, record.prologue])
        || !prologue.has_explicit_successors(&[record.kernel])
        || !kernel.has_explicit_successors(&[record.kernel, record.epilogue])
        || !epilogue.has_explicit_successors(&[record.exit])
    {
        return Err("generated CFG successors do not match the pipeline shape");
    }
    if !function.block_schedule_is_locked(record.prologue)
        || !function.block_schedule_is_locked(record.kernel)
        || !function.block_schedule_is_locked(record.epilogue)
        || super::cfg::MachineCfgFacts::new(function).is_none()
    {
        return Err("generated pipeline is not representable by Machine CFG/liveness");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_MODULO_SCHEDULE_CANDIDATES, ModuloReservationTable, ModuloSchedule, ModuloSearchBudget,
        find_modulo_schedule, minimum_initiation_interval,
    };
    use crate::codegen::riscv::machine::sched_model::{
        InstructionSchedClass, MachineSchedModel, ResourceUsage, SchedResource,
    };
    use crate::codegen::riscv::machine::schedule_dag::ScheduleDag;
    use crate::codegen::riscv::machine::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, RegClass, RvOpcode,
    };
    use crate::hir::symbol::SymbolId;

    #[test]
    fn recurrence_and_resource_lower_bounds_are_computed_independently() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "mii");
        let accumulator = function.add_vreg(RegClass::Int, None, None);
        let independent = function.add_vreg(RegClass::Int, None, None);
        let update = |destination, source| {
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::virt(destination)),
                    MachineOperand::reg(MachineReg::virt(source)),
                    MachineOperand::imm(1),
                ],
            )
        };
        let model = MachineSchedModel::calibrated_for_test(1);
        let dag = ScheduleDag::build_loop(
            &[
                update(accumulator, accumulator),
                update(independent, accumulator),
            ],
            &model,
        )
        .assert_ok();
        let mii = minimum_initiation_interval(&dag, &model).assert_ok();
        assert_eq!(mii.recurrence, 1);
        assert_eq!(mii.resources, 2);
        assert_eq!(mii.minimum, 2);
    }

    #[test]
    fn reservation_table_rejects_modulo_resource_conflicts() {
        let model = MachineSchedModel::calibrated_for_test(1);
        let inst = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::imm(0),
                MachineOperand::imm(0),
                MachineOperand::imm(0),
            ],
        );
        let class = model.class(&inst).assert_ok();
        let mut table = ModuloReservationTable::new(2, &model).assert_ok();
        assert!(table.reserve(0, &class, &model).is_ok());
        assert!(table.reserve(2, &class, &model).is_err());
    }

    #[test]
    fn reservation_rejects_one_instruction_wrapping_over_its_own_slot() {
        let model = MachineSchedModel::calibrated_for_test(1);
        let class = InstructionSchedClass {
            latency: 1,
            micro_ops: 1,
            resources: vec![ResourceUsage {
                resource: SchedResource::Integer,
                cycles: 3,
            }],
        };
        let mut table = ModuloReservationTable::new(2, &model).assert_ok();
        assert!(table.reserve(0, &class, &model).is_err());
    }

    #[test]
    fn verifier_checks_dependences_and_resources() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "verify");
        let value = function.add_vreg(RegClass::Int, None, None);
        let update = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::imm(1),
            ],
        );
        let model = MachineSchedModel::calibrated_for_test(1);
        let dag = ScheduleDag::build_loop(&[update], &model).assert_ok();
        let schedule = ModuloSchedule {
            initiation_interval: 1,
            cycles: vec![0],
        };
        assert!(schedule.verify(&dag, &model).is_ok());
        assert_eq!(
            schedule.cycle(crate::codegen::riscv::machine::schedule_dag::SchedNodeId(0)),
            Some(0)
        );
    }

    #[test]
    fn placement_assigns_distinct_modulo_slots_to_resource_conflicts() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "placement");
        let lhs = function.add_vreg(RegClass::Int, None, None);
        let rhs = function.add_vreg(RegClass::Int, None, None);
        let independent = |value| {
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            )
        };
        let model = MachineSchedModel::calibrated_for_test(1);
        let dag =
            ScheduleDag::build_loop(&[independent(lhs), independent(rhs)], &model).assert_ok();
        let schedule = find_modulo_schedule(&dag, &model, 2, ModuloSearchBudget { max_states: 16 })
            .assert_ok();
        assert!(schedule.verify(&dag, &model).is_ok());
        assert_ne!(
            schedule.cycles[0].rem_euclid(2),
            schedule.cycles[1].rem_euclid(2)
        );
    }

    #[test]
    fn recurrence_latency_raises_the_minimum_ii() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "recurrence-latency");
        let value = function.add_vreg(RegClass::Int, None, None);
        let update = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::imm(1),
            ],
        );
        let model = MachineSchedModel::calibrated_for_test(1).with_class_for_test(
            MachineOpcode::Rv(RvOpcode::Addi),
            InstructionSchedClass {
                latency: 3,
                micro_ops: 1,
                resources: vec![ResourceUsage {
                    resource: SchedResource::Integer,
                    cycles: 1,
                }],
            },
        );
        let dag = ScheduleDag::build_loop(&[update], &model).assert_ok();
        let mii = minimum_initiation_interval(&dag, &model).assert_ok();
        assert_eq!(mii.recurrence, 3);
        assert_eq!(mii.resources, 1);
        assert_eq!(mii.minimum, 3);
        assert!(
            find_modulo_schedule(
                &dag,
                &model,
                mii.minimum,
                ModuloSearchBudget { max_states: 8 }
            )
            .is_ok()
        );
    }

    #[test]
    fn eligibility_accepts_only_the_proven_counted_self_loop_body() {
        let (function, loop_block) = counted_self_loop(8);
        let model = memory_test_model();
        let (plans, stats) =
            super::analyze_modulo_loops(&function, &model, ModuloSearchBudget { max_states: 64 });
        assert_eq!(stats.loops_seen, 1);
        assert_eq!(stats.candidates, 1);
        assert!(stats.schedules_found >= 1, "{stats:?}");
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].loop_block, loop_block);
        assert_eq!(
            plans[0]
                .body_locations
                .iter()
                .map(|location| (location.block, location.index))
                .collect::<Vec<_>>(),
            vec![
                (loop_block, 0),
                (loop_block, 1),
                (loop_block, 2),
                (loop_block, 3),
            ]
        );
        assert!(plans[0].codegen_permitted);
        assert!(plans[0].schedule_candidates.len() <= MAX_MODULO_SCHEDULE_CANDIDATES);
        assert!(plans[0].schedule_candidates.iter().all(|schedule| {
            schedule
                .cycles
                .iter()
                .any(|cycle| *cycle >= i64::from(schedule.initiation_interval))
        }));
    }

    #[test]
    fn explicit_timing_does_not_bypass_opcode_legality() {
        let (mut function, loop_block) = counted_self_loop(8);
        let Some(block) = function.blocks.get_mut(loop_block) else {
            panic!("counted loop block must exist");
        };
        block.insts[0] = MachineInst::new(MachineOpcode::Rv(RvOpcode::Fence), Vec::new());
        let model = memory_test_model().with_class_for_test(
            MachineOpcode::Rv(RvOpcode::Fence),
            InstructionSchedClass {
                latency: 1,
                micro_ops: 1,
                resources: vec![ResourceUsage {
                    resource: SchedResource::Integer,
                    cycles: 1,
                }],
            },
        );
        let (plans, stats) =
            super::analyze_modulo_loops(&function, &model, ModuloSearchBudget { max_states: 128 });
        assert!(plans.is_empty());
        assert_eq!(stats.rejected_opcode, 1);
    }

    #[test]
    fn expansion_builds_guarded_locked_prologue_kernel_and_epilogue() {
        let (mut function, scalar_loop) = counted_self_loop(8);
        let model = memory_test_model();
        let stats = super::pipeline_modulo_loops(
            &mut function,
            &model,
            ModuloSearchBudget { max_states: 64 },
        )
        .assert_ok();
        assert_eq!(stats.loops_pipelined, 1, "{stats:?}");
        assert_eq!(stats.prologue_blocks, 1);
        assert_eq!(stats.kernel_blocks, 1);
        assert_eq!(stats.epilogue_blocks, 1);
        assert!(function.blocks.get(scalar_loop).is_some());
        assert!(crate::codegen::riscv::machine::verify_machine_function(&function).is_ok());

        let locked_before = function
            .blocks
            .iter()
            .filter(|(block, _)| function.block_schedule_is_locked(*block))
            .map(|(block, data)| (block, data.insts.clone()))
            .collect::<Vec<_>>();
        crate::codegen::riscv::machine::schedule_machine_function(&mut function);
        for (block, insts) in locked_before {
            assert_eq!(
                function.blocks.get(block).map(|data| &data.insts),
                Some(&insts)
            );
        }
    }

    #[test]
    fn expansion_matches_scalar_memory_effects_across_trip_boundaries() {
        let model = memory_test_model();
        let initial_memory = vec![11, 23, 37, 41, 53, 67, 79, 83];
        for bound in -1..=8 {
            let (scalar, _) = counted_self_loop(bound);
            let mut pipelined = scalar.clone();
            let stats = super::pipeline_modulo_loops(
                &mut pipelined,
                &model,
                ModuloSearchBudget { max_states: 128 },
            )
            .assert_ok();
            assert_eq!(stats.loops_pipelined, 1, "bound={bound}: {stats:?}");
            assert_eq!(
                execute_memory_loop(&pipelined, &initial_memory).assert_ok(),
                execute_memory_loop(&scalar, &initial_memory).assert_ok(),
                "memory mismatch for bound {bound}"
            );
        }
    }

    #[test]
    fn expansion_accepts_a_linear_multi_block_iteration() {
        let model = memory_test_model();
        let initial_memory = vec![11, 23, 37, 41, 53, 67, 79, 83];
        let (scalar, header) = counted_linear_multi_block_loop(8);
        let mut pipelined = scalar.clone();
        let stats = super::pipeline_modulo_loops(
            &mut pipelined,
            &model,
            ModuloSearchBudget { max_states: 128 },
        )
        .assert_ok();
        assert_eq!(stats.loops_pipelined, 1, "{stats:?}");
        assert_eq!(
            execute_memory_loop(&pipelined, &initial_memory).assert_ok(),
            execute_memory_loop(&scalar, &initial_memory).assert_ok(),
        );
        let (plans, _) =
            super::analyze_modulo_loops(&scalar, &model, ModuloSearchBudget { max_states: 128 });
        assert!(
            plans[0]
                .body_locations
                .iter()
                .any(|location| location.block != header)
        );
    }

    #[test]
    fn constant_entry_break_is_normalized_to_the_exact_effective_bound() {
        let model = memory_test_model();
        let initial_memory = vec![11, 23, 37, 41, 53, 67, 79, 83];
        for bound in [3, 8] {
            let scalar = counted_constant_break_loop(bound, 5);
            let mut pipelined = scalar.clone();
            let stats = super::pipeline_modulo_loops(
                &mut pipelined,
                &model,
                ModuloSearchBudget { max_states: 256 },
            )
            .assert_ok();
            assert_eq!(stats.eligibility.normalized_constant_breaks, 1);
            assert_eq!(stats.loops_pipelined, 1, "bound={bound}: {stats:?}");
            assert_eq!(
                execute_memory_loop(&pipelined, &initial_memory).assert_ok(),
                execute_memory_loop(&scalar, &initial_memory).assert_ok(),
                "break normalization mismatch for bound {bound}",
            );
        }
    }

    #[test]
    fn expansion_restores_live_outs_across_trip_boundaries() {
        let model = memory_test_model();
        let initial_memory = vec![11, 23, 37, 41, 53, 67, 79, 83];
        for bound in -1..=8 {
            let (scalar, _) = counted_live_out_loop(bound);
            let mut pipelined = scalar.clone();
            let stats = super::pipeline_modulo_loops(
                &mut pipelined,
                &model,
                ModuloSearchBudget { max_states: 256 },
            )
            .assert_ok();
            assert_eq!(stats.loops_pipelined, 1, "bound={bound}: {stats:?}");
            assert_eq!(
                execute_memory_loop(&pipelined, &initial_memory).assert_ok(),
                execute_memory_loop(&scalar, &initial_memory).assert_ok(),
                "live-out mismatch for bound {bound}"
            );
        }
    }

    fn counted_live_out_loop(
        bound_value: i64,
    ) -> (
        MachineFunction,
        crate::codegen::riscv::machine::MachineBlockId,
    ) {
        let (mut function, loop_block) = counted_self_loop(bound_value);
        let accumulator = function.add_vreg(RegClass::Int, Some(crate::mir::MirType::I32), None);
        let result_base = function.add_vreg(RegClass::Int, None, None);
        let Some(preheader) = function.blocks.get_mut(function.entry) else {
            panic!("counted loop preheader must exist");
        };
        let guard_index = preheader.insts.len().saturating_sub(2);
        preheader.insts.insert(
            guard_index,
            MachineInst::new(
                MachineOpcode::Pseudo(crate::codegen::riscv::machine::PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(accumulator)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        preheader.insts.insert(
            guard_index + 1,
            MachineInst::new(
                MachineOpcode::Pseudo(crate::codegen::riscv::machine::PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(result_base)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        let Some(loop_data) = function.blocks.get_mut(loop_block) else {
            panic!("counted loop body must exist");
        };
        let control_start = loop_data.insts.len().saturating_sub(4);
        loop_data.insts.insert(
            control_start,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addiw),
                vec![
                    MachineOperand::reg(MachineReg::virt(accumulator)),
                    MachineOperand::reg(MachineReg::virt(accumulator)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        let Some(exit) = function
            .blocks
            .iter()
            .find_map(|(block, data)| (data.label.as_deref() == Some("exit")).then_some(block))
        else {
            panic!("counted loop exit must exist");
        };
        let Some(exit_data) = function.blocks.get_mut(exit) else {
            panic!("counted loop exit data must exist");
        };
        exit_data.insts.insert(
            0,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::virt(accumulator)),
                    MachineOperand::reg(MachineReg::virt(result_base)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        (function, loop_block)
    }

    fn counted_self_loop(
        bound_value: i64,
    ) -> (
        MachineFunction,
        crate::codegen::riscv::machine::MachineBlockId,
    ) {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "counted");
        let preheader = function.entry;
        let loop_block = function.append_block(Some("loop".to_string()));
        let exit = function.append_block(Some("exit".to_string()));
        let iv = function.add_vreg(RegClass::Int, Some(crate::mir::MirType::I32), None);
        let next_iv = function.add_vreg(RegClass::Int, Some(crate::mir::MirType::I32), None);
        let bound = function.add_vreg(RegClass::Int, Some(crate::mir::MirType::I32), None);
        let cursor = function.add_vreg(RegClass::Int, None, None);
        let loaded = function.add_vreg(RegClass::Int, Some(crate::mir::MirType::I32), None);
        let incremented = function.add_vreg(RegClass::Int, Some(crate::mir::MirType::I32), None);
        let load_imm = |destination, value| {
            MachineInst::new(
                MachineOpcode::Pseudo(crate::codegen::riscv::machine::PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(destination)),
                    MachineOperand::imm(value),
                ],
            )
        };
        function.append_inst(preheader, load_imm(iv, 0));
        function.append_inst(preheader, load_imm(bound, bound_value));
        function.append_inst(preheader, load_imm(cursor, 0));
        function.append_inst(
            preheader,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bge),
                vec![
                    MachineOperand::reg(MachineReg::virt(iv)),
                    MachineOperand::reg(MachineReg::virt(bound)),
                    MachineOperand::block(exit),
                ],
            ),
        );
        function.append_inst(preheader, zero_jump(loop_block));
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Lw),
                vec![
                    MachineOperand::reg(MachineReg::virt(loaded)),
                    MachineOperand::reg(MachineReg::virt(cursor)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::virt(incremented)),
                    MachineOperand::reg(MachineReg::virt(loaded)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::virt(incremented)),
                    MachineOperand::reg(MachineReg::virt(cursor)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::virt(cursor)),
                    MachineOperand::reg(MachineReg::virt(cursor)),
                    MachineOperand::imm(4),
                ],
            ),
        );
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addiw),
                vec![
                    MachineOperand::reg(MachineReg::virt(next_iv)),
                    MachineOperand::reg(MachineReg::virt(iv)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Pseudo(crate::codegen::riscv::machine::PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::virt(iv)),
                    MachineOperand::reg(MachineReg::virt(next_iv)),
                ],
            ),
        );
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Blt),
                vec![
                    MachineOperand::reg(MachineReg::virt(iv)),
                    MachineOperand::reg(MachineReg::virt(bound)),
                    MachineOperand::block(loop_block),
                ],
            ),
        );
        function.append_inst(loop_block, zero_jump(exit));
        function.append_inst(
            exit,
            MachineInst::new(
                MachineOpcode::Pseudo(crate::codegen::riscv::machine::PseudoOpcode::Return),
                Vec::new(),
            ),
        );
        (function, loop_block)
    }

    fn counted_linear_multi_block_loop(
        bound_value: i64,
    ) -> (
        MachineFunction,
        crate::codegen::riscv::machine::MachineBlockId,
    ) {
        let (mut function, header) = counted_self_loop(bound_value);
        let body = function.append_block(Some("body.tail".to_string()));
        let latch = function.append_block(Some("latch".to_string()));
        let Some(header_data) = function.blocks.get_mut(header) else {
            panic!("counted loop header must exist");
        };
        let control = header_data.insts.split_off(4);
        let body_tail = header_data.insts.split_off(2);
        header_data.insts.push(zero_jump(body));
        let Some(body_data) = function.blocks.get_mut(body) else {
            panic!("counted loop body tail must exist");
        };
        body_data.insts = body_tail;
        body_data.insts.push(zero_jump(latch));
        let Some(latch_data) = function.blocks.get_mut(latch) else {
            panic!("counted loop latch must exist");
        };
        latch_data.insts = control;
        (function, header)
    }

    fn counted_constant_break_loop(bound_value: i64, break_limit: i64) -> MachineFunction {
        let (mut function, body) = counted_linear_multi_block_loop(bound_value);
        let break_header = function.append_block(Some("break.header".to_string()));
        let (iv, exit) = {
            let Some(preheader) = function.blocks.get(function.entry) else {
                panic!("counted loop preheader must exist");
            };
            let guard_index = preheader.insts.len().saturating_sub(2);
            let Some(MachineOperand::Reg(MachineReg::Virt(iv))) = preheader
                .insts
                .get(guard_index)
                .and_then(|inst| inst.operands.first())
            else {
                panic!("counted loop guard must use the IV");
            };
            let Some(MachineOperand::Block(exit)) = preheader
                .insts
                .get(guard_index)
                .and_then(|inst| inst.operands.get(2))
            else {
                panic!("counted loop guard must name the exit");
            };
            (*iv, *exit)
        };
        let limit = function.add_vreg(RegClass::Int, Some(crate::mir::MirType::I32), None);
        function.append_inst(break_header, super::load_imm(limit, break_limit));
        function.append_inst(
            break_header,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bne),
                vec![
                    MachineOperand::reg(MachineReg::virt(iv)),
                    MachineOperand::reg(MachineReg::virt(limit)),
                    MachineOperand::block(body),
                ],
            ),
        );
        function.append_inst(break_header, zero_jump(exit));

        let Some(preheader) = function.blocks.get_mut(function.entry) else {
            panic!("counted loop preheader must exist");
        };
        let jump_index = preheader.insts.len().saturating_sub(1);
        preheader.insts[jump_index] = zero_jump(break_header);
        for (_, block) in function.blocks.iter_mut() {
            for inst in &mut block.insts {
                if inst.opcode != MachineOpcode::Rv(RvOpcode::Blt) {
                    continue;
                }
                if let Some(MachineOperand::Block(target)) = inst.operands.get_mut(2) {
                    if *target == body {
                        *target = break_header;
                    }
                }
            }
        }
        function
    }

    fn memory_test_model() -> MachineSchedModel {
        MachineSchedModel::calibrated_for_test(2).with_class_for_test(
            MachineOpcode::Rv(RvOpcode::Lw),
            InstructionSchedClass {
                latency: 2,
                micro_ops: 1,
                resources: vec![ResourceUsage {
                    resource: SchedResource::LoadStore,
                    cycles: 1,
                }],
            },
        )
    }

    fn execute_memory_loop(
        function: &MachineFunction,
        initial_memory: &[i64],
    ) -> Result<Vec<i64>, &'static str> {
        let mut registers = std::collections::BTreeMap::<u32, i64>::new();
        let mut memory = initial_memory.to_vec();
        let mut block = function.entry;
        let mut steps = 0usize;
        loop {
            steps = steps.checked_add(1).ok_or("execution step overflow")?;
            if steps > 1_000 {
                return Err("machine test execution did not terminate");
            }
            let data = function
                .blocks
                .get(block)
                .ok_or("missing execution block")?;
            let mut transferred = false;
            for inst in &data.insts {
                match (inst.opcode, inst.operands.as_slice()) {
                    (
                        MachineOpcode::Pseudo(
                            crate::codegen::riscv::machine::PseudoOpcode::LoadImm,
                        ),
                        [
                            MachineOperand::Reg(MachineReg::Virt(destination)),
                            MachineOperand::Imm(value),
                        ],
                    ) => {
                        registers.insert(destination.raw(), *value);
                    }
                    (
                        MachineOpcode::Pseudo(crate::codegen::riscv::machine::PseudoOpcode::Copy),
                        [
                            MachineOperand::Reg(MachineReg::Virt(destination)),
                            MachineOperand::Reg(source),
                        ],
                    ) => {
                        let value = read_test_register(&registers, *source)?;
                        registers.insert(destination.raw(), value);
                    }
                    (
                        MachineOpcode::Pseudo(
                            crate::codegen::riscv::machine::PseudoOpcode::ParallelCopy,
                        ),
                        operands,
                    ) => {
                        if operands.len() % 2 != 0 {
                            return Err("invalid parallel copy");
                        }
                        let mut pending = Vec::new();
                        for pair in operands.chunks_exact(2) {
                            let [
                                MachineOperand::Reg(MachineReg::Virt(destination)),
                                MachineOperand::Reg(source),
                            ] = pair
                            else {
                                return Err("unsupported parallel copy operand");
                            };
                            pending.push((*destination, read_test_register(&registers, *source)?));
                        }
                        for (destination, value) in pending {
                            registers.insert(destination.raw(), value);
                        }
                    }
                    (
                        MachineOpcode::Rv(RvOpcode::Addi | RvOpcode::Addiw),
                        [
                            MachineOperand::Reg(MachineReg::Virt(destination)),
                            MachineOperand::Reg(source),
                            MachineOperand::Imm(immediate),
                        ],
                    ) => {
                        let value = read_test_register(&registers, *source)? + immediate;
                        let value = if inst.opcode == MachineOpcode::Rv(RvOpcode::Addiw) {
                            i64::from(value as i32)
                        } else {
                            value
                        };
                        registers.insert(destination.raw(), value);
                    }
                    (
                        MachineOpcode::Rv(
                            opcode
                            @ (RvOpcode::Sub | RvOpcode::Xor | RvOpcode::And | RvOpcode::Slt),
                        ),
                        [
                            MachineOperand::Reg(MachineReg::Virt(destination)),
                            MachineOperand::Reg(lhs),
                            MachineOperand::Reg(rhs),
                        ],
                    ) => {
                        let lhs = read_test_register(&registers, *lhs)?;
                        let rhs = read_test_register(&registers, *rhs)?;
                        let value = match opcode {
                            RvOpcode::Sub => lhs.wrapping_sub(rhs),
                            RvOpcode::Xor => lhs ^ rhs,
                            RvOpcode::And => lhs & rhs,
                            RvOpcode::Slt => i64::from(lhs < rhs),
                            _ => return Err("unsupported test integer operation"),
                        };
                        registers.insert(destination.raw(), value);
                    }
                    (
                        MachineOpcode::Rv(RvOpcode::Lw),
                        [
                            MachineOperand::Reg(MachineReg::Virt(destination)),
                            MachineOperand::Reg(base),
                            MachineOperand::Imm(offset),
                        ],
                    ) => {
                        let address = read_test_register(&registers, *base)? + offset;
                        let index = memory_index(address, memory.len())?;
                        registers.insert(destination.raw(), i64::from(memory[index] as i32));
                    }
                    (
                        MachineOpcode::Rv(RvOpcode::Sw),
                        [
                            MachineOperand::Reg(source),
                            MachineOperand::Reg(base),
                            MachineOperand::Imm(offset),
                        ],
                    ) => {
                        let address = read_test_register(&registers, *base)? + offset;
                        let index = memory_index(address, memory.len())?;
                        memory[index] = i64::from(read_test_register(&registers, *source)? as i32);
                    }
                    (
                        MachineOpcode::Rv(
                            RvOpcode::Bge | RvOpcode::Blt | RvOpcode::Beq | RvOpcode::Bne,
                        ),
                        [
                            MachineOperand::Reg(lhs),
                            MachineOperand::Reg(rhs),
                            MachineOperand::Block(target),
                        ],
                    ) => {
                        let lhs = read_test_register(&registers, *lhs)?;
                        let rhs = read_test_register(&registers, *rhs)?;
                        let taken = match inst.opcode {
                            MachineOpcode::Rv(RvOpcode::Bge) => lhs >= rhs,
                            MachineOpcode::Rv(RvOpcode::Blt) => lhs < rhs,
                            MachineOpcode::Rv(RvOpcode::Beq) => lhs == rhs,
                            MachineOpcode::Rv(RvOpcode::Bne) => lhs != rhs,
                            _ => false,
                        };
                        if taken {
                            block = *target;
                            transferred = true;
                            break;
                        }
                    }
                    (
                        MachineOpcode::Rv(RvOpcode::Jal),
                        [
                            MachineOperand::Reg(MachineReg::Phys(_)),
                            MachineOperand::Block(target),
                        ],
                    ) => {
                        block = *target;
                        transferred = true;
                        break;
                    }
                    (
                        MachineOpcode::Pseudo(crate::codegen::riscv::machine::PseudoOpcode::Return),
                        [],
                    ) => return Ok(memory),
                    _ => return Err("unsupported instruction in machine semantic test"),
                }
            }
            if !transferred {
                return Err("machine test block did not transfer control");
            }
        }
    }

    fn read_test_register(
        registers: &std::collections::BTreeMap<u32, i64>,
        register: MachineReg,
    ) -> Result<i64, &'static str> {
        match register {
            MachineReg::Virt(vreg) => registers
                .get(&vreg.raw())
                .copied()
                .ok_or("read of undefined virtual register"),
            MachineReg::Phys(reg) if reg == crate::codegen::riscv::machine::target::ZERO => Ok(0),
            MachineReg::Phys(_) => Err("unsupported physical register in machine semantic test"),
        }
    }

    fn memory_index(address: i64, length: usize) -> Result<usize, &'static str> {
        if address < 0 || address % 4 != 0 {
            return Err("unaligned or negative machine test address");
        }
        let index = usize::try_from(address / 4).map_err(|_| "machine test address overflow")?;
        (index < length)
            .then_some(index)
            .ok_or("machine test address out of bounds")
    }

    fn zero_jump(target: crate::codegen::riscv::machine::MachineBlockId) -> MachineInst {
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(
                    crate::codegen::riscv::machine::target::ZERO,
                )),
                MachineOperand::block(target),
            ],
        )
    }

    trait AssertOk<T> {
        fn assert_ok(self) -> T;
    }

    impl<T, E: std::fmt::Debug> AssertOk<T> for Result<T, E> {
        fn assert_ok(self) -> T {
            match self {
                Ok(value) => value,
                Err(error) => panic!("expected Ok, got {error:?}"),
            }
        }
    }
}
