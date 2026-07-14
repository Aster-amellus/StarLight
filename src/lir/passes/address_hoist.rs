use std::collections::{BTreeMap, BTreeSet};

use super::copy_propagation::copy_vreg;
use super::*;
use crate::lir::LirBlockId;

const MAX_LOOP_INVARIANT_BASES: usize = 2;

#[derive(Debug, Clone)]
struct IndexBaseCandidate {
    place: LirPlace,
    first_statement: usize,
    last_statement: usize,
    count: usize,
    deps: Vec<VRegId>,
}

#[derive(Debug, Clone)]
struct NaturalLoop {
    header: LirBlockId,
    preheader: LirBlockId,
    blocks: BTreeSet<LirBlockId>,
    must_execute_blocks: BTreeSet<LirBlockId>,
}

pub(super) fn hoist_repeated_index_bases(function: &mut LirFunction) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let candidates = repeated_block_index_bases(&block.statements);
        if candidates.is_empty() {
            continue;
        }

        let mut rewritten = Vec::with_capacity(block.statements.len());
        let mut hoisted = BTreeMap::<LirPlace, VRegId>::new();
        for (index, mut statement) in block.statements.drain(..).enumerate() {
            let mut replacements = BTreeMap::<LirPlace, VRegId>::new();
            for (key, place) in candidates
                .iter()
                .filter(|(_, candidate)| candidate.first_statement == index)
                .map(|(key, candidate)| (key.clone(), candidate.place.clone()))
            {
                let Some(element) = index_place_element(&place) else {
                    continue;
                };
                let addr = function.vregs.push(crate::lir::VRegDecl {
                    name: Some("row.addr".to_string()),
                    ty: crate::mir::MirType::Pointer { pointee: element },
                    kind: crate::mir::LocalKind::Temp,
                    source: None,
                });
                replacements.insert(key.clone(), addr);
                hoisted.insert(key, addr);
                rewritten.push(LirStatement::Assign {
                    place: LirPlace::VReg(addr),
                    rvalue: LirRvalue::AddressOf(place),
                });
            }

            if !replacements.is_empty() {
                changed = true;
            }
            for (key, _) in candidates.iter().filter(|(_, candidate)| {
                candidate.first_statement < index && index <= candidate.last_statement
            }) {
                if let Some(addr) = hoisted.get(key).copied() {
                    replacements.entry(key.clone()).or_insert(addr);
                }
            }
            if !replacements.is_empty() {
                rewrite_statement_index_bases(&mut statement, &replacements);
            }
            rewritten.push(statement);
        }
        block.statements = rewritten;
    }
    changed
}

/// Materialize profitable nested-index bases in canonical natural-loop
/// preheaders. This only moves pure address arithmetic: every accepted operand
/// is a constant or vreg, every dependency is loop invariant, and the use must
/// execute on a path that reaches the single latch.
pub(super) fn hoist_loop_invariant_index_bases(function: &mut LirFunction) -> bool {
    let mut loops = natural_loops(function);
    // Process containing loops first. A base invariant in an outer loop should
    // be materialized once there instead of separately in each nested loop.
    loops.sort_by_key(|loop_info| {
        (
            std::cmp::Reverse(loop_info.blocks.len()),
            loop_info.header.raw(),
        )
    });

    let mut changed = false;
    let mut hoisted_regions = Vec::<(BTreeSet<LirBlockId>, usize)>::new();
    for loop_info in loops {
        if loop_contains_call(function, &loop_info.blocks)
            || matches!(
                function
                    .blocks
                    .get(loop_info.preheader)
                    .map(|block| &block.terminator),
                Some(LirTerminator::Call { .. })
            )
        {
            continue;
        }

        let inherited_pressure = hoisted_regions
            .iter()
            .filter(|(blocks, _)| blocks.contains(&loop_info.header))
            .map(|(_, count)| *count)
            .sum::<usize>();
        let existing_pressure = loop_base_count_in_block(function, loop_info.preheader);
        // A prior cleanup invocation may already have materialized bases for
        // nested loops. They are live together with any pointer introduced for
        // this containing loop, so reserve their pressure before adding more.
        let descendant_pressure = loop_info
            .blocks
            .iter()
            .map(|block| loop_base_count_in_block(function, *block))
            .sum::<usize>();
        let available = MAX_LOOP_INVARIANT_BASES.saturating_sub(
            inherited_pressure
                .saturating_add(existing_pressure)
                .saturating_add(descendant_pressure),
        );
        if available == 0 {
            if existing_pressure > 0 {
                hoisted_regions.push((loop_info.blocks.clone(), existing_pressure));
            }
            continue;
        }

        let candidates = loop_invariant_index_base_candidates(function, &loop_info);
        if candidates.is_empty() {
            if existing_pressure > 0 {
                hoisted_regions.push((loop_info.blocks.clone(), existing_pressure));
            }
            continue;
        }

        let mut replacements = BTreeMap::<LirPlace, VRegId>::new();
        let mut materializations = Vec::new();
        // PERF: A dynamic scaled row base lowers to a multiply/add chain on
        // RV64GC. Hoisting at most two pointers removes that chain from the hot
        // loop while bounding the extra live integer registers; h-8-01 has two
        // independent table rows and zero baseline spills.
        for candidate in candidates.into_iter().take(available) {
            let Some(element) = index_place_element(&candidate.place) else {
                continue;
            };
            let addr = function.vregs.push(crate::lir::VRegDecl {
                name: Some("loop.index.base".to_string()),
                ty: crate::mir::MirType::Pointer { pointee: element },
                kind: crate::mir::LocalKind::Temp,
                source: None,
            });
            replacements.insert(candidate.place.clone(), addr);
            materializations.push(LirStatement::Assign {
                place: LirPlace::VReg(addr),
                rvalue: LirRvalue::AddressOf(candidate.place),
            });
        }
        if replacements.is_empty() {
            continue;
        }

        let Some(preheader) = function.blocks.get_mut(loop_info.preheader) else {
            continue;
        };
        preheader.statements.extend(materializations);

        for block_id in &loop_info.blocks {
            let Some(block) = function.blocks.get_mut(*block_id) else {
                continue;
            };
            for statement in &mut block.statements {
                rewrite_statement_index_bases(statement, &replacements);
            }
            rewrite_terminator_index_bases(&mut block.terminator, &replacements);
        }
        hoisted_regions.push((
            loop_info.blocks.clone(),
            existing_pressure + replacements.len(),
        ));
        changed = true;
    }
    changed
}

fn loop_base_count_in_block(function: &LirFunction, block_id: LirBlockId) -> usize {
    // Keep the pressure budget stable across repeated cleanup entry. Later
    // block-local cleanup may rewrite the marked AddressOf into a Use, but the
    // marker vreg still holds one loop-live pointer and consumes the budget.
    let Some(block) = function.blocks.get(block_id) else {
        return 0;
    };
    block
        .statements
        .iter()
        .filter(|statement| {
            let LirStatement::Assign {
                place: LirPlace::VReg(vreg),
                ..
            } = statement
            else {
                return false;
            };
            function
                .vregs
                .get(*vreg)
                .and_then(|decl| decl.name.as_deref())
                == Some("loop.index.base")
        })
        .count()
}

fn loop_invariant_index_base_candidates(
    function: &LirFunction,
    loop_info: &NaturalLoop,
) -> Vec<IndexBaseCandidate> {
    let defined = loop_defined_vregs(function, &loop_info.blocks);
    let mut candidates = BTreeMap::<LirPlace, IndexBaseCandidate>::new();
    let mut use_blocks = BTreeMap::<LirPlace, BTreeSet<LirBlockId>>::new();
    let mut position = 0usize;

    for block_id in &loop_info.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        let mut block_candidates = BTreeMap::<LirPlace, IndexBaseCandidate>::new();
        for statement in &block.statements {
            collect_statement_index_base_candidates(statement, position, &mut block_candidates);
            position += 1;
        }
        collect_terminator_index_base_candidates(
            &block.terminator,
            position,
            &mut block_candidates,
        );
        position += 1;
        for (place, candidate) in block_candidates {
            use_blocks
                .entry(place.clone())
                .or_default()
                .insert(*block_id);
            candidates
                .entry(place)
                .and_modify(|combined| {
                    combined.count += candidate.count;
                    combined.last_statement = candidate.last_statement;
                })
                .or_insert(candidate);
        }
    }

    candidates.retain(|place, candidate| {
        // A cold sibling use does not amortize preheader materialization. At
        // least one occurrence must dominate the latch, so repeated backedges
        // actually reuse the cached address.
        let executes_on_backedge = use_blocks.get(place).is_some_and(|blocks| {
            blocks
                .iter()
                .any(|block| loop_info.must_execute_blocks.contains(block))
        });
        address_expr_is_memory_free(&candidate.place)
            && candidate.deps.iter().all(|dep| !defined.contains(dep))
            && executes_on_backedge
            && (candidate.count > 1 || has_dynamic_scaled_index(&candidate.place))
    });
    let mut candidates = candidates.into_values().collect::<Vec<_>>();
    candidates.sort_by(|lhs, rhs| {
        rhs.count
            .cmp(&lhs.count)
            .then_with(|| lhs.place.cmp(&rhs.place))
    });
    candidates
}

fn loop_defined_vregs(function: &LirFunction, blocks: &BTreeSet<LirBlockId>) -> BTreeSet<VRegId> {
    let mut defined = BTreeSet::new();
    for block_id in blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let LirStatement::Assign {
                place: LirPlace::VReg(vreg),
                ..
            } = statement
            {
                defined.insert(*vreg);
            }
        }
        if let LirTerminator::Call {
            destination: Some(LirPlace::VReg(vreg)),
            ..
        } = &block.terminator
        {
            defined.insert(*vreg);
        }
    }
    defined
}

fn loop_contains_call(function: &LirFunction, blocks: &BTreeSet<LirBlockId>) -> bool {
    blocks.iter().any(|block_id| {
        function
            .blocks
            .get(*block_id)
            .is_some_and(|block| matches!(block.terminator, LirTerminator::Call { .. }))
    })
}

fn has_dynamic_scaled_index(place: &LirPlace) -> bool {
    matches!(
        place,
        LirPlace::Index { index, stride, .. }
            if *stride > 1 && !matches!(index, LirOperand::Const(_))
    )
}

fn natural_loops(function: &LirFunction) -> Vec<NaturalLoop> {
    let reachable = reachable_blocks(function);
    let predecessors = block_predecessors(function, &reachable);
    let dominators = block_dominators(function.entry, &reachable, &predecessors);
    let mut latches = BTreeMap::<LirBlockId, Vec<LirBlockId>>::new();

    for block_id in &reachable {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for successor in block_successors(&block.terminator) {
            if dominates(&dominators, successor, *block_id) {
                let entries = latches.entry(successor).or_default();
                if !entries.contains(block_id) {
                    entries.push(*block_id);
                }
            }
        }
    }

    let mut loops = Vec::new();
    for (header, latches) in latches {
        // Multiple latches and non-dedicated entries need edge placement or an
        // address phi. This bounded transform deliberately handles neither.
        let [latch] = latches.as_slice() else {
            continue;
        };
        let blocks = natural_loop_blocks(header, *latch, &predecessors);
        if blocks
            .iter()
            .any(|block| !dominates(&dominators, header, *block))
        {
            continue;
        }
        let outside = predecessors
            .get(&header)
            .into_iter()
            .flatten()
            .filter(|predecessor| !blocks.contains(predecessor))
            .copied()
            .collect::<Vec<_>>();
        let [preheader] = outside.as_slice() else {
            continue;
        };
        let Some(preheader_block) = function.blocks.get(*preheader) else {
            continue;
        };
        let successors = block_successors(&preheader_block.terminator);
        if successors.as_slice() != [header] {
            continue;
        }
        loops.push(NaturalLoop {
            header,
            preheader: *preheader,
            must_execute_blocks: blocks
                .iter()
                .filter(|block| dominates(&dominators, **block, *latch))
                .copied()
                .collect(),
            blocks,
        });
    }
    loops
}

fn reachable_blocks(function: &LirFunction) -> BTreeSet<LirBlockId> {
    let mut reachable = BTreeSet::new();
    let mut worklist = vec![function.entry];
    while let Some(block_id) = worklist.pop() {
        if !reachable.insert(block_id) {
            continue;
        }
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        worklist.extend(block_successors(&block.terminator));
    }
    reachable
}

fn block_predecessors(
    function: &LirFunction,
    reachable: &BTreeSet<LirBlockId>,
) -> BTreeMap<LirBlockId, Vec<LirBlockId>> {
    let mut predecessors = reachable
        .iter()
        .map(|block| (*block, Vec::new()))
        .collect::<BTreeMap<_, _>>();
    for block_id in reachable {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for successor in block_successors(&block.terminator) {
            let Some(entries) = predecessors.get_mut(&successor) else {
                continue;
            };
            if !entries.contains(block_id) {
                entries.push(*block_id);
            }
        }
    }
    predecessors
}

fn block_dominators(
    entry: LirBlockId,
    reachable: &BTreeSet<LirBlockId>,
    predecessors: &BTreeMap<LirBlockId, Vec<LirBlockId>>,
) -> BTreeMap<LirBlockId, BTreeSet<LirBlockId>> {
    let mut dominators = reachable
        .iter()
        .map(|block| {
            let initial = if *block == entry {
                BTreeSet::from([entry])
            } else {
                reachable.clone()
            };
            (*block, initial)
        })
        .collect::<BTreeMap<_, _>>();

    loop {
        let mut changed = false;
        for block in reachable.iter().copied().filter(|block| *block != entry) {
            let Some(block_predecessors) = predecessors.get(&block) else {
                continue;
            };
            let Some((first, rest)) = block_predecessors.split_first() else {
                continue;
            };
            let Some(mut next) = dominators.get(first).cloned() else {
                continue;
            };
            for predecessor in rest {
                let Some(predecessor_dominators) = dominators.get(predecessor) else {
                    continue;
                };
                next.retain(|candidate| predecessor_dominators.contains(candidate));
            }
            next.insert(block);
            if dominators.get(&block) != Some(&next) {
                dominators.insert(block, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    dominators
}

fn dominates(
    dominators: &BTreeMap<LirBlockId, BTreeSet<LirBlockId>>,
    dominator: LirBlockId,
    block: LirBlockId,
) -> bool {
    dominators
        .get(&block)
        .is_some_and(|entries| entries.contains(&dominator))
}

fn natural_loop_blocks(
    header: LirBlockId,
    latch: LirBlockId,
    predecessors: &BTreeMap<LirBlockId, Vec<LirBlockId>>,
) -> BTreeSet<LirBlockId> {
    let mut blocks = BTreeSet::from([header, latch]);
    let mut worklist = if latch == header {
        Vec::new()
    } else {
        vec![latch]
    };
    while let Some(block) = worklist.pop() {
        for predecessor in predecessors.get(&block).into_iter().flatten() {
            if blocks.insert(*predecessor) && *predecessor != header {
                worklist.push(*predecessor);
            }
        }
    }
    blocks
}

fn block_successors(terminator: &LirTerminator) -> Vec<LirBlockId> {
    let mut successors = Vec::new();
    match terminator {
        LirTerminator::Goto(target) | LirTerminator::Call { target, .. } => {
            successors.push(*target);
        }
        LirTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_unique_block(&mut successors, *false_target);
            push_unique_block(&mut successors, *true_target);
        }
        LirTerminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            push_unique_block(&mut successors, *default_target);
            for case in cases {
                push_unique_block(&mut successors, case.target);
            }
        }
        LirTerminator::Return(_) | LirTerminator::Unreachable => {}
    }
    successors
}

fn push_unique_block(blocks: &mut Vec<LirBlockId>, block: LirBlockId) {
    if !blocks.contains(&block) {
        blocks.push(block);
    }
}

fn repeated_block_index_bases(
    statements: &[LirStatement],
) -> BTreeMap<LirPlace, IndexBaseCandidate> {
    let mut candidates = BTreeMap::<LirPlace, IndexBaseCandidate>::new();
    for (index, statement) in statements.iter().enumerate() {
        collect_statement_index_base_candidates(statement, index, &mut candidates);
    }

    candidates.retain(|_, candidate| {
        candidate.count > 1
            && address_expr_is_memory_free(&candidate.place)
            && !candidate_has_move_operand(candidate)
            && !candidate_dependency_redefined(statements, candidate)
    });
    candidates
}

fn collect_statement_index_base_candidates(
    statement: &LirStatement,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            collect_place_index_base_candidates(place, statement_index, candidates);
            collect_rvalue_index_base_candidates(rvalue, statement_index, candidates);
        }
        LirStatement::Store { address, value, .. } => {
            collect_operand_index_base_candidates(address, statement_index, candidates);
            collect_operand_index_base_candidates(value, statement_index, candidates);
        }
        LirStatement::ZeroInit { place, .. } => {
            collect_place_index_base_candidates(place, statement_index, candidates);
        }
    }
}

fn collect_terminator_index_base_candidates(
    terminator: &LirTerminator,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } | LirTerminator::SwitchInt { discr, .. } => {
            collect_operand_index_base_candidates(discr, statement_index, candidates);
        }
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                collect_operand_index_base_candidates(arg, statement_index, candidates);
            }
            if let Some(destination) = destination {
                collect_place_index_base_candidates(destination, statement_index, candidates);
            }
        }
        LirTerminator::Return(Some(value)) => {
            collect_operand_index_base_candidates(value, statement_index, candidates);
        }
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

fn collect_rvalue_index_base_candidates(
    rvalue: &LirRvalue,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match rvalue {
        LirRvalue::Use(operand) => {
            collect_operand_index_base_candidates(operand, statement_index, candidates);
        }
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_index_base_candidates(arg, statement_index, candidates);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_index_base_candidates(lhs, statement_index, candidates);
            collect_operand_index_base_candidates(rhs, statement_index, candidates);
        }
        LirRvalue::AddressOf(place) => {
            collect_address_of_index_base_candidate(place, statement_index, candidates);
            collect_place_index_base_candidates(place, statement_index, candidates);
        }
        LirRvalue::Load(place) => {
            collect_place_index_base_candidates(place, statement_index, candidates);
        }
    }
}

fn collect_address_of_index_base_candidate(
    place: &LirPlace,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    if matches!(place, LirPlace::Index { .. }) {
        record_index_base_candidate(place, statement_index, candidates);
    }
}

fn collect_operand_index_base_candidates(
    operand: &LirOperand,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            collect_place_index_base_candidates(place, statement_index, candidates);
        }
        LirOperand::Const(_) => {}
    }
}

fn collect_place_index_base_candidates(
    place: &LirPlace,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match place {
        LirPlace::Index { base, index, .. } => {
            if matches!(base.as_ref(), LirPlace::Index { .. }) {
                record_index_base_candidate(base, statement_index, candidates);
            }
            collect_place_index_base_candidates(base, statement_index, candidates);
            collect_operand_index_base_candidates(index, statement_index, candidates);
        }
        LirPlace::Deref(address) => {
            collect_operand_index_base_candidates(address, statement_index, candidates);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn record_index_base_candidate(
    place: &LirPlace,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    let key = place.clone();
    let mut deps = Vec::new();
    collect_place_vregs(place, &mut deps);
    candidates
        .entry(key)
        .and_modify(|candidate| {
            candidate.count += 1;
            candidate.last_statement = statement_index;
        })
        .or_insert(IndexBaseCandidate {
            place: place.clone(),
            first_statement: statement_index,
            last_statement: statement_index,
            count: 1,
            deps,
        });
}

fn candidate_has_move_operand(candidate: &IndexBaseCandidate) -> bool {
    place_has_move_operand(&candidate.place)
}

fn place_has_move_operand(place: &LirPlace) -> bool {
    match place {
        LirPlace::Deref(address) => operand_has_move_place(address),
        LirPlace::Index { base, index, .. } => {
            place_has_move_operand(base) || operand_has_move_place(index)
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => false,
    }
}

fn operand_has_move_place(operand: &LirOperand) -> bool {
    match operand {
        LirOperand::Move(_) => true,
        LirOperand::Copy(place) => place_has_move_operand(place),
        LirOperand::Const(_) => false,
    }
}

fn candidate_dependency_redefined(
    statements: &[LirStatement],
    candidate: &IndexBaseCandidate,
) -> bool {
    statements[candidate.first_statement..=candidate.last_statement]
        .iter()
        .any(|statement| statement_defines_any(statement, &candidate.deps))
}

fn statement_defines_any(statement: &LirStatement, deps: &[VRegId]) -> bool {
    match statement {
        LirStatement::Assign {
            place: LirPlace::VReg(vreg),
            ..
        } => deps.contains(vreg),
        LirStatement::Assign { .. }
        | LirStatement::Store { .. }
        | LirStatement::ZeroInit { .. } => false,
    }
}

pub(super) fn rewrite_statement_index_bases(
    statement: &mut LirStatement,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            rewrite_place_index_bases(place, replacements);
            rewrite_rvalue_index_bases(rvalue, replacements);
        }
        LirStatement::Store { address, value, .. } => {
            rewrite_operand_index_bases(address, replacements);
            rewrite_operand_index_bases(value, replacements);
        }
        LirStatement::ZeroInit { place, .. } => rewrite_place_index_bases(place, replacements),
    }
}

fn rewrite_terminator_index_bases(
    terminator: &mut LirTerminator,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } | LirTerminator::SwitchInt { discr, .. } => {
            rewrite_operand_index_bases(discr, replacements);
        }
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand_index_bases(arg, replacements);
            }
            if let Some(destination) = destination {
                rewrite_place_index_bases(destination, replacements);
            }
        }
        LirTerminator::Return(Some(value)) => {
            rewrite_operand_index_bases(value, replacements);
        }
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

pub(super) fn rewrite_rvalue_index_bases(
    rvalue: &mut LirRvalue,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    if let LirRvalue::AddressOf(place) = rvalue {
        if let Some(addr) = replacements.get(place).copied() {
            *rvalue = LirRvalue::Use(copy_vreg(addr));
            return;
        }
    }
    match rvalue {
        LirRvalue::Use(operand) => rewrite_operand_index_bases(operand, replacements),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            rewrite_operand_index_bases(arg, replacements);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand_index_bases(lhs, replacements);
            rewrite_operand_index_bases(rhs, replacements);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            rewrite_place_index_bases(place, replacements);
        }
    }
}

pub(super) fn rewrite_operand_index_bases(
    operand: &mut LirOperand,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            rewrite_place_index_bases(place, replacements);
        }
        LirOperand::Const(_) => {}
    }
}

pub(super) fn rewrite_place_index_bases(
    place: &mut LirPlace,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match place {
        LirPlace::Index { base, index, .. } => {
            if let Some(addr) = replacements.get(base.as_ref()).copied() {
                **base = LirPlace::Deref(Box::new(copy_vreg(addr)));
            } else {
                rewrite_place_index_bases(base, replacements);
            }
            rewrite_operand_index_bases(index, replacements);
        }
        LirPlace::Deref(address) => rewrite_operand_index_bases(address, replacements),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn collect_place_vregs(place: &LirPlace, out: &mut Vec<VRegId>) {
    match place {
        LirPlace::VReg(vreg) => push_unique_vreg(out, *vreg),
        LirPlace::Deref(address) => collect_operand_vregs(address, out),
        LirPlace::Index { base, index, .. } => {
            collect_place_vregs(base, out);
            collect_operand_vregs(index, out);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn collect_operand_vregs(operand: &LirOperand, out: &mut Vec<VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => collect_place_vregs(place, out),
        LirOperand::Const(_) => {}
    }
}

fn push_unique_vreg(vregs: &mut Vec<VRegId>, vreg: VRegId) {
    if !vregs.contains(&vreg) {
        vregs.push(vreg);
    }
}

pub(super) fn index_place_element(place: &LirPlace) -> Option<ScalarType> {
    match place {
        LirPlace::Index { element, .. } => Some(*element),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) | LirPlace::Deref(_) => {
            None
        }
    }
}

fn address_expr_is_memory_free(place: &LirPlace) -> bool {
    // Address materialization may move before the original use. Reject nested
    // memory operands so caching cannot freeze a value changed by a store and
    // loop-preheader speculation remains non-faulting integer arithmetic.
    match place {
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => true,
        LirPlace::Deref(address) => address_operand_is_register_or_const(address),
        LirPlace::Index { base, index, .. } => {
            address_expr_is_memory_free(base) && address_operand_is_register_or_const(index)
        }
    }
}

fn address_operand_is_register_or_const(operand: &LirOperand) -> bool {
    match operand {
        LirOperand::Const(_) => true,
        LirOperand::Copy(place) => matches!(place.as_ref(), LirPlace::VReg(_)),
        LirOperand::Move(_) => false,
    }
}
