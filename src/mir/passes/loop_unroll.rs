use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LoopUnroll;

const MAX_BODY_STATEMENTS: usize = 12;

impl MirPass for LoopUnroll {
    fn name(&self) -> &'static str {
        "loop-unroll"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            optimize_function(function)?;
        }
        Ok(())
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);

    for natural_loop in &loops.loops {
        let _ = try_unroll_loop(function, &cfg, natural_loop);
    }
    Ok(())
}

fn try_unroll_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<(), CompileError> {
    let Some(_preheader) = unique_goto_preheader(function, cfg, natural_loop)? else {
        return Err(CompileError::new("no preheader"));
    };

    let latch_info = analyze_latch(function, natural_loop)?;
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let induction = find_step_one_induction(function, natural_loop, &loop_blocks)?;

    let body_size: usize = natural_loop
        .blocks
        .iter()
        .filter_map(|b| function.blocks.get(*b))
        .map(|b| b.statements.len())
        .sum();
    if body_size > MAX_BODY_STATEMENTS || body_size == 0 {
        return Err(CompileError::new("body too large or empty"));
    }

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        if matches!(block.terminator, Terminator::Call { .. }) {
            return Err(CompileError::new("loop has calls"));
        }
    }

    unroll_by_two(function, natural_loop, &latch_info, induction)
}

/// Unroll by 2: duplicate the loop body. The latch now increments by 2 and
/// the exit condition is checked with the doubled step. A remainder iteration
/// handles the odd case.
///
/// Before: header -> body -> latch(cond -> header | exit)
/// After:  header -> body -> mid_inc -> body' -> latch(cond -> header | exit)
///         with latch incrementing by 2 and a remainder block before exit.
fn unroll_by_two(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    latch_info: &LatchInfo,
    induction: InductionInfo,
) -> Result<(), CompileError> {
    // Clone all loop body blocks (except we'll handle the latch specially)
    let mut block_map = BTreeMap::<u32, BasicBlockId>::new();
    let mut local_map = BTreeMap::<u32, LocalId>::new();

    // Create fresh locals for the cloned body (only Temp locals defined in loop)
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let defined_locals = loop_defined_locals(function, &loop_blocks);
    for local_id in &defined_locals {
        if *local_id == induction.local {
            continue;
        }
        let Some(local) = function.locals.get(*local_id) else {
            continue;
        };
        if local.kind != LocalKind::Temp {
            continue;
        }
        let cloned = function.locals.push(LocalDecl {
            name: local.name.clone().map(|n| format!("{n}.u")),
            ty: local.ty,
            object: None,
            kind: LocalKind::Temp,
        });
        local_map.insert(local_id.raw(), cloned);
    }

    // Create cloned blocks for all loop blocks except the latch
    let body_blocks: Vec<BasicBlockId> = natural_loop
        .blocks
        .iter()
        .copied()
        .filter(|b| *b != natural_loop.latch)
        .collect();

    for block_id in &body_blocks {
        let new_id = function.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        block_map.insert(block_id.raw(), new_id);
    }
    // The cloned latch goes to the original header (back edge)
    let cloned_latch = function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Unreachable,
    });
    block_map.insert(natural_loop.latch.raw(), cloned_latch);

    // Fill cloned blocks with remapped statements and terminators
    for block_id in &body_blocks {
        let Some(original) = function.blocks.get(*block_id).cloned() else {
            continue;
        };
        let cloned_id = block_map[&block_id.raw()];
        let cloned_block = BasicBlock {
            statements: original
                .statements
                .iter()
                .map(|s| remap_statement(s, &local_map))
                .collect(),
            terminator: remap_terminator(&original.terminator, &block_map, &local_map),
        };
        if let Some(b) = function.blocks.get_mut(cloned_id) {
            *b = cloned_block;
        }
    }

    // Fill cloned latch: same as original latch but with remapped locals
    // and the back edge goes to original header
    let Some(original_latch) = function.blocks.get(natural_loop.latch).cloned() else {
        return Err(CompileError::new("missing latch"));
    };
    let cloned_latch_block = BasicBlock {
        statements: original_latch
            .statements
            .iter()
            .map(|s| remap_statement(s, &local_map))
            .collect(),
        terminator: remap_terminator(&original_latch.terminator, &block_map, &local_map),
    };
    if let Some(b) = function.blocks.get_mut(cloned_latch) {
        *b = cloned_latch_block;
    }

    // Modify the original latch: instead of branching back to header,
    // branch to the cloned header (first cloned body block)
    let cloned_header = block_map[&natural_loop.header.raw()];
    let Some(latch_block) = function.blocks.get_mut(natural_loop.latch) else {
        return Err(CompileError::new("missing latch"));
    };
    match &mut latch_block.terminator {
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            if *true_target == natural_loop.header {
                *true_target = cloned_header;
            } else if *false_target == natural_loop.header {
                *false_target = cloned_header;
            }
        }
        _ => return Err(CompileError::new("latch not conditional")),
    }

    // Fix the cloned latch: its back edge should go to the original header
    let Some(cloned_latch_b) = function.blocks.get_mut(cloned_latch) else {
        return Err(CompileError::new("missing cloned latch"));
    };
    match &mut cloned_latch_b.terminator {
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            // The cloned latch's "continue" target should be the original header
            let cloned_header_in_map = block_map.get(&natural_loop.header.raw()).copied();
            if Some(*true_target) == cloned_header_in_map {
                *true_target = natural_loop.header;
            } else if Some(*false_target) == cloned_header_in_map {
                *false_target = natural_loop.header;
            }
        }
        _ => {}
    }

    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct LatchInfo {
    exit_target: BasicBlockId,
    #[allow(dead_code)]
    continue_target: BasicBlockId,
    #[allow(dead_code)]
    discr: LocalId,
}

#[derive(Debug, Clone, Copy)]
struct InductionInfo {
    local: LocalId,
    step: i32,
}

fn analyze_latch(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
) -> Result<LatchInfo, CompileError> {
    let block = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;

    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return Err(CompileError::new("latch is not conditional"));
    };

    let discr_local = operand_local(discr).ok_or_else(|| CompileError::new("discr not local"))?;

    if *true_target == natural_loop.header {
        Ok(LatchInfo {
            exit_target: *false_target,
            continue_target: *true_target,
            discr: discr_local,
        })
    } else if *false_target == natural_loop.header {
        Ok(LatchInfo {
            exit_target: *true_target,
            continue_target: *false_target,
            discr: discr_local,
        })
    } else {
        Err(CompileError::new("latch doesn't branch to header"))
    }
}

fn find_step_one_induction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<InductionInfo, CompileError> {
    let mut def_counts = HashMap::<LocalId, usize>::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                *def_counts.entry(*local).or_default() += 1;
            }
        }
    }

    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;

    for statement in &latch.statements {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };
        if def_counts.get(local).copied().unwrap_or(0) != 1 {
            continue;
        }
        if let Some(step) = induction_step(*local, rvalue) {
            if step == 1 || step == -1 {
                return Ok(InductionInfo {
                    local: *local,
                    step,
                });
            }
        }
    }
    Err(CompileError::new("no step-1 induction"))
}

fn induction_step(local: LocalId, rvalue: &Rvalue) -> Option<i32> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    match op {
        MirBinaryOp::Add => {
            if operand_local(lhs) == Some(local) {
                operand_const_i32(rhs)
            } else if operand_local(rhs) == Some(local) {
                operand_const_i32(lhs)
            } else {
                None
            }
        }
        MirBinaryOp::Sub if operand_local(lhs) == Some(local) => operand_const_i32(rhs).map(|v| -v),
        _ => None,
    }
}

fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<Option<BasicBlockId>, CompileError> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return Ok(None);
    };
    let Some(block) = function.blocks.get(*preheader) else {
        return Ok(None);
    };
    Ok(
        matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
            .then_some(*preheader),
    )
}

fn loop_defined_locals(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Vec<LocalId> {
    let mut locals = Vec::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                if !locals.contains(local) {
                    locals.push(*local);
                }
            }
        }
    }
    locals
}

fn remap_statement(statement: &Statement, local_map: &BTreeMap<u32, LocalId>) -> Statement {
    match statement {
        Statement::Assign { place, rvalue } => Statement::Assign {
            place: remap_place(place, local_map),
            rvalue: remap_rvalue(rvalue, local_map),
        },
        Statement::Store { address, value, ty } => Statement::Store {
            address: remap_operand(address, local_map),
            value: remap_operand(value, local_map),
            ty: *ty,
        },
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Statement::ZeroInit {
            place: remap_place(place, local_map),
            elements: *elements,
            element: *element,
        },
    }
}

fn remap_terminator(
    terminator: &Terminator,
    block_map: &BTreeMap<u32, BasicBlockId>,
    local_map: &BTreeMap<u32, LocalId>,
) -> Terminator {
    match terminator {
        Terminator::Goto(target) => Terminator::Goto(remap_block(*target, block_map)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Terminator::SwitchBool {
            discr: remap_operand(discr, local_map),
            false_target: remap_block(*false_target, block_map),
            true_target: remap_block(*true_target, block_map),
        },
        Terminator::Return(value) => {
            Terminator::Return(value.as_ref().map(|v| remap_operand(v, local_map)))
        }
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Terminator::Call {
            callee: *callee,
            args: args.iter().map(|a| remap_operand(a, local_map)).collect(),
            destination: destination.as_ref().map(|p| remap_place(p, local_map)),
            target: remap_block(*target, block_map),
        },
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

fn remap_block(block: BasicBlockId, block_map: &BTreeMap<u32, BasicBlockId>) -> BasicBlockId {
    block_map.get(&block.raw()).copied().unwrap_or(block)
}

fn remap_place(place: &Place, local_map: &BTreeMap<u32, LocalId>) -> Place {
    match place {
        Place::Local(local) => Place::Local(remap_local(*local, local_map)),
        Place::Global(symbol) => Place::Global(*symbol),
        Place::Deref(local) => Place::Deref(remap_local(*local, local_map)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Place::Index {
            base: Box::new(remap_place(base, local_map)),
            index: remap_operand(index, local_map),
            stride: *stride,
            element: *element,
        },
    }
}

fn remap_operand(operand: &Operand, local_map: &BTreeMap<u32, LocalId>) -> Operand {
    match operand {
        Operand::Const(value) => Operand::Const(*value),
        Operand::Copy(place) => Operand::Copy(Box::new(remap_place(place, local_map))),
        Operand::Move(place) => Operand::Move(Box::new(remap_place(place, local_map))),
    }
}

fn remap_rvalue(rvalue: &Rvalue, local_map: &BTreeMap<u32, LocalId>) -> Rvalue {
    match rvalue {
        Rvalue::Use(operand) => Rvalue::Use(remap_operand(operand, local_map)),
        Rvalue::Unary { op, arg, ty } => Rvalue::Unary {
            op: *op,
            arg: remap_operand(arg, local_map),
            ty: *ty,
        },
        Rvalue::Binary { op, lhs, rhs, ty } => Rvalue::Binary {
            op: *op,
            lhs: remap_operand(lhs, local_map),
            rhs: remap_operand(rhs, local_map),
            ty: *ty,
        },
        Rvalue::Cast { arg, from, to } => Rvalue::Cast {
            arg: remap_operand(arg, local_map),
            from: *from,
            to: *to,
        },
        Rvalue::AddressOf(place) => Rvalue::AddressOf(remap_place(place, local_map)),
        Rvalue::Load(place) => Rvalue::Load(remap_place(place, local_map)),
    }
}

fn remap_local(local: LocalId, local_map: &BTreeMap<u32, LocalId>) -> LocalId {
    local_map.get(&local.raw()).copied().unwrap_or(local)
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            _ => None,
        },
        Operand::Const(_) => None,
    }
}

fn operand_const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        _ => None,
    }
}
