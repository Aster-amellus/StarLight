use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct ReductionExpand;

impl MirPass for ReductionExpand {
    fn name(&self) -> &'static str {
        "reduction-expand"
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
        if try_expand_loop(function, &cfg, natural_loop).is_ok() {
            break;
        }
    }
    Ok(())
}

fn try_expand_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<(), CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop)? else {
        return Err(CompileError::new("no preheader"));
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if loop_blocks.len() != 2 {
        return Err(CompileError::new("unsupported loop shape"));
    }
    let loop_shape = analyze_loop_shape(function, natural_loop, &loop_blocks)?;
    if loop_shape.body_target != natural_loop.latch {
        return Err(CompileError::new("loop body is not latch"));
    }
    let induction = find_step_one_induction(function, natural_loop, &loop_blocks)?;
    let reduction = find_reduction(function, natural_loop, &loop_blocks, induction.local)?;
    if reduction.acc == induction.local {
        return Err(CompileError::new("induction is accumulator"));
    }
    if !accumulator_defs_are_reduction_only(function, &loop_blocks, reduction) {
        return Err(CompileError::new("accumulator has non-reduction defs"));
    }
    if !header_condition_has_only_induction_loop_dependency(
        function,
        natural_loop.header,
        &loop_blocks,
        induction.local,
    ) {
        return Err(CompileError::new(
            "header condition has unsupported loop dependency",
        ));
    }
    if !accumulator_uses_are_reduction_only(function, &loop_blocks, reduction) {
        return Err(CompileError::new("accumulator has non-reduction uses"));
    }
    if local_used_in_place_addresses(function, &loop_blocks, reduction.acc) {
        return Err(CompileError::new("accumulator used in address"));
    }
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        if matches!(block.terminator, Terminator::Call { .. }) {
            return Err(CompileError::new("loop has calls"));
        }
        if block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Store { .. } | Statement::ZeroInit { .. }
            )
        }) {
            return Err(CompileError::new("loop has memory writes"));
        }
    }

    expand_by_two(
        function,
        natural_loop,
        preheader,
        loop_shape,
        induction,
        reduction,
    )
}

#[derive(Debug, Clone, Copy)]
struct LoopShape {
    exit_target: BasicBlockId,
    body_target: BasicBlockId,
}

#[derive(Debug, Clone, Copy)]
struct InductionInfo {
    local: LocalId,
}

#[derive(Debug, Clone, Copy)]
struct ReductionInfo {
    acc: LocalId,
    update_block: BasicBlockId,
    update_index: usize,
    assign_index: Option<usize>,
}

fn expand_by_two(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    loop_shape: LoopShape,
    induction: InductionInfo,
    reduction: ReductionInfo,
) -> Result<(), CompileError> {
    let cloned_acc = clone_local(function, reduction.acc, ".red")?;
    let seed = Statement::Assign {
        place: Place::Local(cloned_acc),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
    };
    function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("missing preheader"))?
        .statements
        .push(seed);

    let mut block_map = HashMap::<u32, BasicBlockId>::new();
    let mut local_map = HashMap::<u32, LocalId>::new();
    local_map.insert(reduction.acc.raw(), cloned_acc);

    for block_id in &natural_loop.blocks {
        let new_id = function.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        block_map.insert(block_id.raw(), new_id);
    }

    for block_id in &natural_loop.blocks {
        let Some(original) = function.blocks.get(*block_id).cloned() else {
            return Err(CompileError::new("missing loop block"));
        };
        let cloned_id = block_map[&block_id.raw()];
        let cloned_block = BasicBlock {
            statements: original
                .statements
                .iter()
                .map(|statement| remap_statement(statement, &local_map))
                .collect(),
            terminator: remap_cloned_terminator(
                &original.terminator,
                &block_map,
                &local_map,
                induction.local,
                reduction.acc,
                natural_loop.header,
            ),
        };
        if let Some(block) = function.blocks.get_mut(cloned_id) {
            *block = cloned_block;
        }
    }

    let cloned_header = block_map[&natural_loop.header.raw()];
    let cloned_body = block_map[&loop_shape.body_target.raw()];
    let Some(latch) = function.blocks.get_mut(natural_loop.latch) else {
        return Err(CompileError::new("missing latch"));
    };
    match &mut latch.terminator {
        Terminator::Goto(target) if *target == natural_loop.header => {
            *target = cloned_header;
        }
        _ => return Err(CompileError::new("latch not goto header")),
    }

    let merge = function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(reduction.acc),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_local(reduction.acc),
                rhs: copy_local(cloned_acc),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(loop_shape.exit_target),
    });

    retarget_exit(function, natural_loop.header, loop_shape.exit_target, merge)?;
    retarget_exit(function, cloned_header, loop_shape.exit_target, merge)?;

    if let Some(block) = function.blocks.get_mut(cloned_header) {
        match &mut block.terminator {
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } => {
                if *false_target == loop_shape.body_target {
                    *false_target = cloned_body;
                }
                if *true_target == loop_shape.body_target {
                    *true_target = cloned_body;
                }
            }
            _ => return Err(CompileError::new("cloned header not conditional")),
        }
    }

    Ok(())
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

fn analyze_loop_shape(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<LoopShape, CompileError> {
    let header = function
        .blocks
        .get(natural_loop.header)
        .ok_or_else(|| CompileError::new("missing header"))?;
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = header.terminator
    else {
        return Err(CompileError::new("header not conditional"));
    };
    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;
    if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header) {
        return Err(CompileError::new("latch not goto header"));
    }
    let false_in_loop = loop_blocks.contains(&false_target);
    let true_in_loop = loop_blocks.contains(&true_target);
    match (false_in_loop, true_in_loop) {
        (false, true) => Ok(LoopShape {
            exit_target: false_target,
            body_target: true_target,
        }),
        (true, false) => Ok(LoopShape {
            exit_target: true_target,
            body_target: false_target,
        }),
        _ => Err(CompileError::new("unsupported header targets")),
    }
}

fn find_step_one_induction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<InductionInfo, CompileError> {
    let def_counts = local_def_counts(function, loop_blocks)?;
    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;
    for (index, statement) in latch.statements.iter().enumerate() {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            if let Some(induction) = temp_induction(
                latch.statements.get(index),
                latch.statements.get(index + 1),
                &def_counts,
            ) {
                return Ok(induction);
            }
            continue;
        };
        if def_counts.get(local).copied().unwrap_or(0) != 1 {
            if let Some(induction) = temp_induction(
                latch.statements.get(index),
                latch.statements.get(index + 1),
                &def_counts,
            ) {
                return Ok(induction);
            }
            continue;
        }
        if induction_step(*local, rvalue) == Some(1) {
            return Ok(InductionInfo { local: *local });
        }
        if let Some(induction) = temp_induction(
            latch.statements.get(index),
            latch.statements.get(index + 1),
            &def_counts,
        ) {
            return Ok(induction);
        }
    }
    Err(CompileError::new("no step-1 induction"))
}

fn temp_induction(
    first: Option<&Statement>,
    second: Option<&Statement>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<InductionInfo> {
    let Statement::Assign {
        place: Place::Local(temp),
        rvalue,
    } = first?
    else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(value)),
    } = second?
    else {
        return None;
    };
    if value.as_ref() != &Place::Local(*temp) {
        return None;
    }
    if def_counts.get(local).copied().unwrap_or(0) != 1 {
        return None;
    }
    (induction_step(*local, rvalue) == Some(1)).then_some(InductionInfo { local: *local })
}

fn find_reduction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    induction: LocalId,
) -> Result<ReductionInfo, CompileError> {
    let def_counts = local_def_counts(function, loop_blocks)?;
    let body_id = natural_loop.latch;
    let block = function
        .blocks
        .get(body_id)
        .ok_or_else(|| CompileError::new("missing loop body"))?;
    let mut found = None;
    for (index, statement) in block.statements.iter().enumerate() {
        let Statement::Assign {
            place: Place::Local(value),
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
        } = statement
        else {
            continue;
        };
        let direct_acc = (operand_local(lhs) == Some(*value) || operand_local(rhs) == Some(*value))
            .then_some((*value, None));
        let copied_acc = following_acc_copy(block, index, *value)
            .map(|(assign_index, acc)| (acc, Some(assign_index)));
        let Some((acc, assign_index)) = direct_acc.or(copied_acc) else {
            continue;
        };
        if acc == induction {
            continue;
        }
        let lhs_is_acc = operand_local(lhs) == Some(acc);
        let rhs_is_acc = operand_local(rhs) == Some(acc);
        if lhs_is_acc == rhs_is_acc {
            continue;
        }
        if let Some(assign_index) = assign_index {
            if def_counts.get(value).copied().unwrap_or(0) != 1 {
                continue;
            }
            if local_read_outside_reduction_update(
                function,
                loop_blocks,
                *value,
                body_id,
                index,
                assign_index,
            ) {
                continue;
            }
        }
        if !matches!(
            function.locals.get(acc).map(|local| local.ty),
            Some(MirType::I32)
        ) {
            continue;
        }
        if found.is_some() {
            return Err(CompileError::new("multiple reductions"));
        }
        found = Some(ReductionInfo {
            acc,
            update_block: body_id,
            update_index: index,
            assign_index,
        });
    }
    found.ok_or_else(|| CompileError::new("no reduction"))
}

fn header_condition_has_only_induction_loop_dependency(
    function: &MirFunction,
    header_id: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    local: LocalId,
) -> bool {
    let Some(header) = function.blocks.get(header_id) else {
        return false;
    };
    let Terminator::SwitchBool { discr, .. } = &header.terminator else {
        return false;
    };
    let mut sources = Vec::new();
    let mut seen = HashSet::new();
    collect_operand_source_locals(discr, header, &mut seen, &mut sources);
    let loop_defined = loop_defined_locals(function, loop_blocks)
        .into_iter()
        .collect::<HashSet<_>>();
    sources.contains(&local)
        && sources
            .iter()
            .all(|source| *source == local || !loop_defined.contains(source))
}

fn accumulator_defs_are_reduction_only(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    reduction: ReductionInfo,
) -> bool {
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (index, statement) in block.statements.iter().enumerate() {
            if !statement_defines_local(statement, reduction.acc) {
                continue;
            }
            if !is_reduction_statement(*block_id, index, reduction) {
                return false;
            }
        }
    }
    true
}

fn accumulator_uses_are_reduction_only(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    reduction: ReductionInfo,
) -> bool {
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (index, statement) in block.statements.iter().enumerate() {
            if statement_reads_local(statement, reduction.acc)
                && !is_reduction_statement(*block_id, index, reduction)
            {
                return false;
            }
        }
        if terminator_reads_local(&block.terminator, reduction.acc) {
            return false;
        }
    }
    true
}

fn is_reduction_statement(block_id: BasicBlockId, index: usize, reduction: ReductionInfo) -> bool {
    block_id == reduction.update_block
        && (index == reduction.update_index || Some(index) == reduction.assign_index)
}

fn following_acc_copy(
    block: &BasicBlock,
    update_index: usize,
    value: LocalId,
) -> Option<(usize, LocalId)> {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue: Rvalue::Use(Operand::Copy(src)),
    } = block.statements.get(update_index + 1)?
    else {
        return None;
    };
    (src.as_ref() == &Place::Local(value)).then_some((update_index + 1, *dst))
}

fn local_read_outside_reduction_update(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    local: LocalId,
    update_block: BasicBlockId,
    update_index: usize,
    assign_index: usize,
) -> bool {
    for (block_id, block) in function.blocks.iter() {
        for (index, statement) in block.statements.iter().enumerate() {
            if block_id == update_block && (index == update_index || index == assign_index) {
                continue;
            }
            if statement_reads_local(statement, local) {
                return true;
            }
        }
        if !loop_blocks.contains(&block_id) && terminator_reads_local(&block.terminator, local) {
            return true;
        }
        if loop_blocks.contains(&block_id) && terminator_reads_local(&block.terminator, local) {
            return true;
        }
    }
    false
}

fn local_def_counts(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<HashMap<LocalId, usize>, CompileError> {
    let mut counts = HashMap::new();
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("invalid loop block"))?;
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                *counts.entry(*local).or_insert(0) += 1;
            }
        }
    }
    Ok(counts)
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

fn clone_local(
    function: &mut MirFunction,
    local_id: LocalId,
    suffix: &str,
) -> Result<LocalId, CompileError> {
    let local = function
        .locals
        .get(local_id)
        .ok_or_else(|| CompileError::new("invalid local"))?;
    Ok(function.locals.push(LocalDecl {
        name: local.name.clone().map(|name| format!("{name}{suffix}")),
        ty: local.ty,
        object: None,
        kind: LocalKind::Temp,
    }))
}

fn remap_cloned_terminator(
    terminator: &Terminator,
    block_map: &HashMap<u32, BasicBlockId>,
    local_map: &HashMap<u32, LocalId>,
    induction: LocalId,
    acc: LocalId,
    header: BasicBlockId,
) -> Terminator {
    match terminator {
        Terminator::Goto(target) if *target == header => Terminator::Goto(header),
        Terminator::Goto(target) => Terminator::Goto(remap_block(*target, block_map)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Terminator::SwitchBool {
            discr: remap_operand_except(discr, local_map, &[induction, acc]),
            false_target: remap_backedge(*false_target, block_map, header),
            true_target: remap_backedge(*true_target, block_map, header),
        },
        Terminator::Call { .. } => Terminator::Unreachable,
        Terminator::Return(value) => {
            Terminator::Return(value.as_ref().map(|v| remap_operand(v, local_map)))
        }
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

fn remap_backedge(
    block: BasicBlockId,
    block_map: &HashMap<u32, BasicBlockId>,
    header: BasicBlockId,
) -> BasicBlockId {
    if block == header {
        header
    } else {
        remap_block(block, block_map)
    }
}

fn retarget_exit(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    exit: BasicBlockId,
    merge: BasicBlockId,
) -> Result<(), CompileError> {
    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new("missing latch"));
    };
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &mut block.terminator
    else {
        return Err(CompileError::new("latch not conditional"));
    };
    if *false_target == exit {
        *false_target = merge;
    }
    if *true_target == exit {
        *true_target = merge;
    }
    Ok(())
}

fn remap_statement(statement: &Statement, local_map: &HashMap<u32, LocalId>) -> Statement {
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

fn remap_rvalue(rvalue: &Rvalue, local_map: &HashMap<u32, LocalId>) -> Rvalue {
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

fn remap_operand(operand: &Operand, local_map: &HashMap<u32, LocalId>) -> Operand {
    remap_operand_except(operand, local_map, &[])
}

fn remap_operand_except(
    operand: &Operand,
    local_map: &HashMap<u32, LocalId>,
    keep: &[LocalId],
) -> Operand {
    match operand {
        Operand::Const(value) => Operand::Const(*value),
        Operand::Copy(place) => Operand::Copy(Box::new(remap_place_except(place, local_map, keep))),
        Operand::Move(place) => Operand::Move(Box::new(remap_place_except(place, local_map, keep))),
    }
}

fn remap_place(place: &Place, local_map: &HashMap<u32, LocalId>) -> Place {
    remap_place_except(place, local_map, &[])
}

fn remap_place_except(place: &Place, local_map: &HashMap<u32, LocalId>, keep: &[LocalId]) -> Place {
    match place {
        Place::Local(local) if keep.contains(local) => Place::Local(*local),
        Place::Local(local) => Place::Local(remap_local(*local, local_map)),
        Place::Global(symbol) => Place::Global(*symbol),
        Place::Deref(local) if keep.contains(local) => Place::Deref(*local),
        Place::Deref(local) => Place::Deref(remap_local(*local, local_map)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Place::Index {
            base: Box::new(remap_place_except(base, local_map, keep)),
            index: remap_operand_except(index, local_map, keep),
            stride: *stride,
            element: *element,
        },
    }
}

fn remap_block(block: BasicBlockId, block_map: &HashMap<u32, BasicBlockId>) -> BasicBlockId {
    block_map.get(&block.raw()).copied().unwrap_or(block)
}

fn remap_local(local: LocalId, local_map: &HashMap<u32, LocalId>) -> LocalId {
    local_map.get(&local.raw()).copied().unwrap_or(local)
}

fn local_used_in_place_addresses(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    local: LocalId,
) -> bool {
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if statement_address_uses_local(statement, local) {
                return true;
            }
        }
        if terminator_address_uses_local(&block.terminator, local) {
            return true;
        }
    }
    false
}

fn statement_address_uses_local(statement: &Statement, local: LocalId) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_address_uses_local(place, local) || rvalue_address_uses_local(rvalue, local)
        }
        Statement::Store { address, value, .. } => {
            operand_address_uses_local(address, local) || operand_address_uses_local(value, local)
        }
        Statement::ZeroInit { place, .. } => place_address_uses_local(place, local),
    }
}

fn terminator_address_uses_local(terminator: &Terminator, local: LocalId) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_address_uses_local(discr, local),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter()
                .any(|arg| operand_address_uses_local(arg, local))
                || destination
                    .as_ref()
                    .is_some_and(|place| place_address_uses_local(place, local))
        }
        Terminator::Return(Some(value)) => operand_address_uses_local(value, local),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => false,
    }
}

fn statement_reads_local(statement: &Statement, local: LocalId) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            rvalue_reads_local(rvalue, local) || place_address_reads_local(place, local)
        }
        Statement::Store { address, value, .. } => {
            operand_reads_local(address, local) || operand_reads_local(value, local)
        }
        Statement::ZeroInit { place, .. } => place_address_reads_local(place, local),
    }
}

fn statement_defines_local(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(dst),
            ..
        } if *dst == local
    )
}

fn collect_rvalue_source_locals(
    rvalue: &Rvalue,
    header: &BasicBlock,
    seen: &mut HashSet<LocalId>,
    out: &mut Vec<LocalId>,
) {
    match rvalue {
        Rvalue::Use(operand) => collect_operand_source_locals(operand, header, seen, out),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_source_locals(arg, header, seen, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_source_locals(lhs, header, seen, out);
            collect_operand_source_locals(rhs, header, seen, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            collect_place_source_locals(place, header, seen, out);
        }
    }
}

fn collect_operand_source_locals(
    operand: &Operand,
    header: &BasicBlock,
    seen: &mut HashSet<LocalId>,
    out: &mut Vec<LocalId>,
) {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => {
            collect_place_source_locals(place, header, seen, out);
        }
        Operand::Const(_) => {}
    }
}

fn collect_place_source_locals(
    place: &Place,
    header: &BasicBlock,
    seen: &mut HashSet<LocalId>,
    out: &mut Vec<LocalId>,
) {
    match place {
        Place::Local(local) => collect_local_source(*local, header, seen, out),
        Place::Deref(local) => push_unique_local(out, *local),
        Place::Index { base, index, .. } => {
            collect_place_source_locals(base, header, seen, out);
            collect_operand_source_locals(index, header, seen, out);
        }
        Place::Global(_) => {}
    }
}

fn collect_local_source(
    local: LocalId,
    header: &BasicBlock,
    seen: &mut HashSet<LocalId>,
    out: &mut Vec<LocalId>,
) {
    if !seen.insert(local) {
        return;
    }
    if let Some(rvalue) = header
        .statements
        .iter()
        .rev()
        .find_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(dst),
                rvalue,
            } if *dst == local => Some(rvalue),
            _ => None,
        })
    {
        collect_rvalue_source_locals(rvalue, header, seen, out);
    } else {
        push_unique_local(out, local);
    }
}

fn push_unique_local(out: &mut Vec<LocalId>, local: LocalId) {
    if !out.contains(&local) {
        out.push(local);
    }
}

fn terminator_reads_local(terminator: &Terminator, local: LocalId) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_reads_local(discr, local),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter().any(|arg| operand_reads_local(arg, local))
                || destination
                    .as_ref()
                    .is_some_and(|place| place_address_reads_local(place, local))
        }
        Terminator::Return(Some(value)) => operand_reads_local(value, local),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => false,
    }
}

fn rvalue_reads_local(rvalue: &Rvalue, local: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_reads_local(operand, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_reads_local(arg, local),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_reads_local(lhs, local) || operand_reads_local(rhs, local)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => place_address_reads_local(place, local),
    }
}

fn operand_reads_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_value_reads_local(place, local),
        Operand::Const(_) => false,
    }
}

fn place_value_reads_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(value) | Place::Deref(value) => *value == local,
        Place::Index { base, index, .. } => {
            place_address_reads_local(base, local) || operand_reads_local(index, local)
        }
        Place::Global(_) => false,
    }
}

fn place_address_reads_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Index { base, index, .. } => {
            place_address_reads_local(base, local) || operand_reads_local(index, local)
        }
        Place::Deref(value) => *value == local,
        Place::Local(_) | Place::Global(_) => false,
    }
}

fn rvalue_address_uses_local(rvalue: &Rvalue, local: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_address_uses_local(operand, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_address_uses_local(arg, local)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_address_uses_local(lhs, local) || operand_address_uses_local(rhs, local)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => place_address_uses_local(place, local),
    }
}

fn place_address_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Index { base, index, .. } => {
            place_address_uses_local(base, local) || operand_value_uses_local(index, local)
        }
        Place::Deref(value) => *value == local,
        Place::Local(_) | Place::Global(_) => false,
    }
}

fn operand_address_uses_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_address_uses_local(place, local),
        Operand::Const(_) => false,
    }
}

fn operand_value_uses_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_value_uses_local(place, local),
        Operand::Const(_) => false,
    }
}

fn place_value_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(value) | Place::Deref(value) => *value == local,
        Place::Index { base, index, .. } => {
            place_address_uses_local(base, local) || operand_value_uses_local(index, local)
        }
        Place::Global(_) => false,
    }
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

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
