use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::core::liveness::peak_integer_pressure;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{
    statement_defines_local, statement_reads_local, terminator_reads_local,
    visit_statement_operands_mut,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

const MAX_PROJECTED_MIR_INTEGER_PRESSURE: usize = 20;

/// Carries an exact previous-iteration store value into a distance-one load.
///
/// The supported loop is deliberately narrow: a pure counted-loop guard feeds
/// one straight-line body, one i32 cursor advances by one element in the body,
/// and that body reads `P[-1]` before must-executing `P[0] = value`. Unknown
/// aliasing or any additional write that may touch the cursor's object rejects
/// the transform.
pub struct LoopCarriedStoreForwarding;

impl MirPass for LoopCarriedStoreForwarding {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-carried-store-forwarding",
            "STARLIGHT_DISABLE_LOOP_CARRIED_STORE_FORWARDING",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut counters = PassCounters::default();
        let mut total_change = ChangeSet::none();

        for function in &mut program.functions {
            if !has_structural_candidate(function) {
                continue;
            }
            counters.inc("functions_analyzed");
            let analyses = ctx.snapshot_function(
                function,
                AnalysisUsage {
                    alias: true,
                    ..AnalysisUsage::loops()
                },
            );
            let change = optimize_function(function, &analyses, &mut counters)?;
            total_change = total_change.union(change);
        }

        counters.record(self.info().name, ctx);
        Ok(total_change.preserved())
    }
}

#[derive(Debug, Clone, Copy)]
enum Reject {
    ControlShape,
    HeaderShape,
    MemoryShape,
    Alias,
    Pressure,
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        match self {
            Self::Pressure => RejectClass::Profitability,
            Self::ControlShape | Self::HeaderShape | Self::MemoryShape | Self::Alias => {
                RejectClass::Capability
            }
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::ControlShape => "rejected_control_shape",
            Self::HeaderShape => "rejected_header_shape",
            Self::MemoryShape => "rejected_memory_shape",
            Self::Alias => "rejected_alias",
            Self::Pressure => "rejected_pressure",
        }
    }
}

#[derive(Clone)]
struct LoopControl {
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    exit: BasicBlockId,
    condition: LocalId,
    guard_statement: Statement,
}

#[derive(Clone)]
struct Candidate {
    control: LoopControl,
    pointer: LocalId,
    predecessor: Place,
    load_index: usize,
    store_index: usize,
    stored_value: Operand,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut seen_headers = HashSet::new();

    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        if !seen_headers.insert(natural_loop.header)
            || analyses
                .loops()
                .loops
                .iter()
                .filter(|other| other.header == natural_loop.header)
                .count()
                != 1
        {
            counters.reject(Reject::ControlShape);
            continue;
        }

        let Some(control) = discover_control(function, analyses, natural_loop) else {
            counters.reject(Reject::HeaderShape);
            continue;
        };
        let Some(candidate) = discover_memory_candidate(function, natural_loop, control) else {
            counters.reject(Reject::MemoryShape);
            continue;
        };
        counters.inc("candidates_seen");

        if loop_has_may_alias_write(function, natural_loop, &candidate, analyses.alias()) {
            counters.reject(Reject::Alias);
            continue;
        }

        let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
        let existing_pressure = peak_integer_pressure(function, analyses.cfg(), &loop_blocks);
        counters.add("candidate_integer_pressure", existing_pressure);
        if existing_pressure.saturating_add(1) > MAX_PROJECTED_MIR_INTEGER_PRESSURE {
            counters.reject(Reject::Pressure);
            continue;
        }

        rewrite_candidate(function, &candidate)?;
        counters.inc("rewrites");
        counters.inc("loads_removed_per_steady_iteration");
        // The CFG rotation and new loop-carried local invalidate every cached
        // structural, alias, memory-version, and scalar-evolution fact.
        return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
    }

    Ok(ChangeSet::none())
}

fn discover_control(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> Option<LoopControl> {
    if natural_loop.blocks.len() != 2 || natural_loop.header == natural_loop.latch {
        return None;
    }
    let preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)?;
    let header = function.blocks.get(natural_loop.header)?;
    let body = function.blocks.get(natural_loop.latch)?;
    let [guard_statement] = header.statements.as_slice() else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(condition),
        rvalue:
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = guard_statement
    else {
        return None;
    };
    if !matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
    ) || !is_plain_i32_operand(function, lhs)
        || !is_plain_i32_operand(function, rhs)
        || !is_plain_i32_local(function, *condition)
    {
        return None;
    }
    let Terminator::SwitchBool {
        discr: Operand::Copy(discr),
        false_target: exit,
        true_target,
    } = &header.terminator
    else {
        return None;
    };
    if discr.as_ref() != &Place::Local(*condition)
        || *true_target != natural_loop.latch
        || natural_loop.blocks.contains(exit)
        || !matches!(body.terminator, Terminator::Goto(target) if target == natural_loop.header)
    {
        return None;
    }

    let header_predecessors = analyses.cfg().predecessors(natural_loop.header);
    if header_predecessors.len() != 2
        || !header_predecessors.contains(&preheader)
        || !header_predecessors.contains(&natural_loop.latch)
        || analyses.cfg().predecessors(natural_loop.latch) != [natural_loop.header]
        || analyses.cfg().predecessors(*exit) != [natural_loop.header]
    {
        return None;
    }

    // The first iteration bypasses the original header after the same guard is
    // evaluated in the preheader. Its sole definition therefore cannot feed
    // the body or escape; the original header remains the post-iteration test.
    if local_definition_count(function, *condition) != 1
        || local_read_outside_header_terminator(function, natural_loop.header, *condition)
    {
        return None;
    }

    Some(LoopControl {
        preheader,
        header: natural_loop.header,
        body: natural_loop.latch,
        exit: *exit,
        condition: *condition,
        guard_statement: guard_statement.clone(),
    })
}

fn discover_memory_candidate(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    control: LoopControl,
) -> Option<Candidate> {
    let body = function.blocks.get(control.body)?;

    for (update_index, statement) in body.statements.iter().enumerate() {
        let Some(pointer) = unit_i32_pointer_update(function, statement) else {
            continue;
        };
        if loop_local_definition_count(function, natural_loop, pointer) != 1 {
            continue;
        }

        let predecessor = Place::Index {
            base: Box::new(Place::Deref(pointer)),
            index: Operand::Const(ConstValue::I32(-1)),
            stride: 1,
            element: ScalarType::I32,
        };
        let mut load_match = None;
        let mut load_count = 0usize;
        let mut unsupported_move = false;
        let mut store_match = None;
        let mut store_count = 0usize;

        for (index, current) in body.statements.iter().enumerate() {
            let (copies, moved) = exact_copy_loads(current, &predecessor);
            load_count = load_count.saturating_add(copies);
            unsupported_move |= moved;
            if copies != 0 {
                load_match = Some(index);
            }
            if let Some(value) = exact_pointer_store(function, current, pointer) {
                store_count += 1;
                store_match = Some((index, value));
            }
        }

        let (Some(load_index), Some((store_index, stored_value))) = (load_match, store_match)
        else {
            continue;
        };
        if unsupported_move
            || load_count != 1
            || store_count != 1
            || load_index >= store_index
            || store_index >= update_index
        {
            continue;
        }

        return Some(Candidate {
            control,
            pointer,
            predecessor,
            load_index,
            store_index,
            stored_value,
        });
    }

    None
}

fn rewrite_candidate(
    function: &mut MirFunction,
    candidate: &Candidate,
) -> Result<(), CompileError> {
    let carry = function.locals.push(LocalDecl {
        name: Some("loop.carry".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let seed_id = function.blocks.next_id();

    let body = function
        .blocks
        .get_mut(candidate.control.body)
        .ok_or_else(|| {
            CompileError::new("internal error: loop-carried forwarding body disappeared")
        })?;
    if !matches!(body.terminator, Terminator::Goto(target) if target == candidate.control.header) {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding latch changed before rewrite",
        ));
    }
    let load_statement = body
        .statements
        .get_mut(candidate.load_index)
        .ok_or_else(|| {
            CompileError::new("internal error: loop-carried forwarding load disappeared")
        })?;
    let replaced = replace_exact_copy_load(load_statement, &candidate.predecessor, carry);
    if replaced != 1 {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding load shape changed",
        ));
    }
    if body
        .statements
        .get(candidate.store_index)
        .and_then(|statement| exact_pointer_store_from_shape(statement, candidate.pointer))
        != Some(candidate.stored_value.clone())
    {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding store changed before rewrite",
        ));
    }
    body.statements.insert(
        candidate.store_index + 1,
        Statement::Assign {
            place: Place::Local(carry),
            rvalue: Rvalue::Use(candidate.stored_value.clone()),
        },
    );

    let preheader = function
        .blocks
        .get_mut(candidate.control.preheader)
        .ok_or_else(|| {
            CompileError::new("internal error: loop-carried forwarding preheader disappeared")
        })?;
    if !matches!(preheader.terminator, Terminator::Goto(target) if target == candidate.control.header)
    {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding preheader changed before rewrite",
        ));
    }
    preheader
        .statements
        .push(candidate.control.guard_statement.clone());
    preheader.terminator = Terminator::SwitchBool {
        discr: Operand::Copy(Box::new(Place::Local(candidate.control.condition))),
        false_target: candidate.control.exit,
        true_target: seed_id,
    };

    // PERF: One body-only seed load preserves zero-trip behavior. Directly
    // entering the first body avoids duplicating its already-proven pure guard;
    // the store value then supplies every later `P[-1]`, removing one hot LSU
    // operation per steady iteration. Exact cursor, alias, CFG, and pressure
    // gates above are the profitability and legality boundary for this rotate.
    let inserted_seed = function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(carry),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(candidate.predecessor.clone()))),
        }],
        terminator: Terminator::Goto(candidate.control.body),
    });
    if inserted_seed != seed_id {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding seed id changed",
        ));
    }

    Ok(())
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block
            .statements
            .iter()
            .any(|statement| unit_i32_pointer_update(function, statement).is_some())
    })
}

fn unit_i32_pointer_update(function: &MirFunction, statement: &Statement) -> Option<LocalId> {
    let Statement::Assign {
        place: Place::Local(pointer),
        rvalue:
            Rvalue::AddressOf(Place::Index {
                base,
                index: Operand::Const(ConstValue::I32(1)),
                stride: 1,
                element: ScalarType::I32,
            }),
    } = statement
    else {
        return None;
    };
    if base.as_ref() != &Place::Deref(*pointer)
        || !matches!(
            function.locals.get(*pointer).map(|local| local.ty),
            Some(MirType::Pointer {
                pointee: ScalarType::I32
            })
        )
    {
        return None;
    }
    Some(*pointer)
}

fn exact_pointer_store(
    function: &MirFunction,
    statement: &Statement,
    pointer: LocalId,
) -> Option<Operand> {
    let value = exact_pointer_store_from_shape(statement, pointer)?;
    is_plain_i32_operand(function, &value).then_some(value)
}

fn exact_pointer_store_from_shape(statement: &Statement, pointer: LocalId) -> Option<Operand> {
    let Statement::Assign {
        place: Place::Deref(stored_pointer),
        rvalue: Rvalue::Use(value),
    } = statement
    else {
        return None;
    };
    (*stored_pointer == pointer).then(|| value.clone())
}

fn exact_copy_loads(statement: &Statement, target: &Place) -> (usize, bool) {
    match statement {
        Statement::Assign { rvalue, .. } => exact_copy_loads_in_rvalue(rvalue, target),
        Statement::Store { address, value, .. } => combine_load_matches(
            exact_copy_loads_in_operand(address, target),
            exact_copy_loads_in_operand(value, target),
        ),
        Statement::ZeroInit { .. } => (0, false),
    }
}

fn exact_copy_loads_in_rvalue(rvalue: &Rvalue, target: &Place) -> (usize, bool) {
    match rvalue {
        Rvalue::Use(operand)
        | Rvalue::Unary { arg: operand, .. }
        | Rvalue::Cast { arg: operand, .. } => exact_copy_loads_in_operand(operand, target),
        Rvalue::Binary { lhs, rhs, .. } => combine_load_matches(
            exact_copy_loads_in_operand(lhs, target),
            exact_copy_loads_in_operand(rhs, target),
        ),
        Rvalue::Load(place) if place == target => (0, true),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => (0, false),
    }
}

fn exact_copy_loads_in_operand(operand: &Operand, target: &Place) -> (usize, bool) {
    match operand {
        Operand::Copy(place) if place.as_ref() == target => (1, false),
        Operand::Move(place) if place.as_ref() == target => (0, true),
        Operand::Const(_) | Operand::Copy(_) | Operand::Move(_) => (0, false),
    }
}

fn combine_load_matches(lhs: (usize, bool), rhs: (usize, bool)) -> (usize, bool) {
    (lhs.0.saturating_add(rhs.0), lhs.1 || rhs.1)
}

fn replace_exact_copy_load(statement: &mut Statement, target: &Place, carry: LocalId) -> usize {
    let mut replaced = 0usize;
    visit_statement_operands_mut(statement, &mut |operand| {
        if matches!(operand, Operand::Copy(place) if place.as_ref() == target) {
            *operand = Operand::Copy(Box::new(Place::Local(carry)));
            replaced += 1;
        }
    });
    replaced
}

fn loop_has_may_alias_write(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    candidate: &Candidate,
    alias: &AliasFacts,
) -> bool {
    let Some(target_key) = alias.exact_place_key(&Place::Deref(candidate.pointer)) else {
        return true;
    };

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return true;
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if *block_id == candidate.control.body && statement_index == candidate.store_index {
                continue;
            }
            if statement_may_write_key(statement, &target_key, alias) {
                return true;
            }
        }
        if matches!(block.terminator, Terminator::Call { .. }) {
            return true;
        }
    }
    false
}

fn statement_may_write_key(
    statement: &Statement,
    target_key: &MemoryKey,
    alias: &AliasFacts,
) -> bool {
    match statement {
        Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
            alias.key_may_alias_place(target_key, place)
        }
        Statement::Store { address, .. } => alias.key_may_alias_address(target_key, address),
    }
}

fn is_plain_i32_local(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|declaration| declaration.ty == MirType::I32 && declaration.object.is_none())
}

fn is_plain_i32_operand(function: &MirFunction, operand: &Operand) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => {
            matches!(place.as_ref(), Place::Local(local) if is_plain_i32_local(function, *local))
        }
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => false,
    }
}

fn local_definition_count(function: &MirFunction, local: LocalId) -> usize {
    function
        .blocks
        .iter()
        .map(|(_, block)| {
            block
                .statements
                .iter()
                .filter(|statement| statement_defines_local(statement, local))
                .count()
                + usize::from(matches!(
                    block.terminator,
                    Terminator::Call {
                        destination: Some(Place::Local(destination)),
                        ..
                    } if destination == local
                ))
        })
        .sum()
}

fn loop_local_definition_count(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    local: LocalId,
) -> usize {
    natural_loop
        .blocks
        .iter()
        .filter_map(|block| function.blocks.get(*block))
        .map(|block| {
            block
                .statements
                .iter()
                .filter(|statement| statement_defines_local(statement, local))
                .count()
                + usize::from(matches!(
                    block.terminator,
                    Terminator::Call {
                        destination: Some(Place::Local(destination)),
                        ..
                    } if destination == local
                ))
        })
        .sum()
}

fn local_read_outside_header_terminator(
    function: &MirFunction,
    header: BasicBlockId,
    local: LocalId,
) -> bool {
    function.blocks.iter().any(|(block_id, block)| {
        block
            .statements
            .iter()
            .any(|statement| statement_reads_local(statement, local))
            || (block_id != header && terminator_reads_local(&block.terminator, local))
    })
}
