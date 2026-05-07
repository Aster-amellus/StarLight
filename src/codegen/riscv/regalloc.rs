use std::collections::{HashMap, HashSet};

use crate::mir::{
    LocalDecl, LocalId, MirFunction, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

use super::machine::{
    FLOAT_CALLEE_SAVED, INT_CALLEE_SAVED, LiveInterval, PhysReg, RegClass, RegisterAssignments,
    VReg,
};

#[derive(Debug, Clone, Copy)]
struct ActiveInterval {
    interval: LiveInterval,
    reg: PhysReg,
}

#[derive(Debug, Clone, Copy)]
struct IntervalBuilder {
    local: LocalId,
    class: RegClass,
    start: usize,
    end: usize,
}

#[derive(Debug, Clone)]
struct BlockLiveness {
    start: usize,
    end: usize,
    events: Vec<(usize, Vec<LocalAccess>)>,
    uses: HashSet<u32>,
    defs: HashSet<u32>,
    live_in: HashSet<u32>,
    live_out: HashSet<u32>,
    successors: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
enum LocalAccess {
    Use(LocalId),
    Def(LocalId),
}

pub fn allocate_function_registers(function: &MirFunction) -> RegisterAssignments {
    let intervals = collect_intervals(function);
    let mut assignments = RegisterAssignments::new();
    allocate_class(
        &intervals,
        RegClass::Int,
        &INT_CALLEE_SAVED,
        &mut assignments,
    );
    allocate_class(
        &intervals,
        RegClass::Float,
        &FLOAT_CALLEE_SAVED,
        &mut assignments,
    );
    assignments
}

fn allocate_class(
    intervals: &[LiveInterval],
    class: RegClass,
    regs: &[PhysReg],
    assignments: &mut RegisterAssignments,
) {
    let mut class_intervals = intervals
        .iter()
        .copied()
        .filter(|interval| interval.vreg.class() == class)
        .collect::<Vec<_>>();
    class_intervals.sort_by_key(|interval| (interval.start, interval.end, interval.local.raw()));

    let mut free = regs.to_vec();
    free.reverse();
    let mut active = Vec::<ActiveInterval>::new();
    let mut allocated = Vec::<ActiveInterval>::new();

    for interval in class_intervals {
        expire_old_intervals(interval.start, &mut active, &mut allocated, &mut free);
        if let Some(reg) = free.pop() {
            active.push(ActiveInterval { interval, reg });
            continue;
        }

        if let Some(spill_index) = active
            .iter()
            .enumerate()
            .max_by_key(|(_, active)| active.interval.end)
            .map(|(index, _)| index)
        {
            if active[spill_index].interval.end > interval.end {
                let spilled = active.swap_remove(spill_index);
                active.push(ActiveInterval {
                    interval,
                    reg: spilled.reg,
                });
            }
        }
    }

    allocated.extend(active);
    allocated.sort_by_key(|active| active.interval.local.raw());
    for active in allocated {
        assignments.assign(active.interval.local, active.reg);
    }
}

fn expire_old_intervals(
    start: usize,
    active: &mut Vec<ActiveInterval>,
    allocated: &mut Vec<ActiveInterval>,
    free: &mut Vec<PhysReg>,
) {
    let mut index = 0;
    while index < active.len() {
        if active[index].interval.end < start {
            let expired = active.swap_remove(index);
            free.push(expired.reg);
            allocated.push(expired);
        } else {
            index += 1;
        }
    }
}

fn collect_intervals(function: &MirFunction) -> Vec<LiveInterval> {
    let mut eligible = eligible_locals(function);
    remove_address_taken_locals(function, &mut eligible);

    let mut blocks = collect_block_liveness(function, &eligible);
    solve_liveness(&mut blocks);

    let mut builders = HashMap::<u32, IntervalBuilder>::new();
    for block in &blocks {
        for local in block.live_in.iter().chain(block.live_out.iter()) {
            touch_local_raw(*local, block.start, &eligible, &mut builders);
            touch_local_raw(*local, block.end, &eligible, &mut builders);
        }
        for (position, accesses) in &block.events {
            for access in accesses {
                match access {
                    LocalAccess::Use(local) | LocalAccess::Def(local) => {
                        touch_local(*local, *position, &eligible, &mut builders);
                    }
                }
            }
        }
    }

    let mut intervals = builders
        .into_values()
        .map(|builder| LiveInterval {
            local: builder.local,
            vreg: VReg::new(builder.local.raw(), builder.class),
            start: builder.start,
            end: builder.end,
        })
        .collect::<Vec<_>>();
    intervals.sort_by_key(|interval| (interval.start, interval.end, interval.local.raw()));
    intervals
}

fn collect_block_liveness(
    function: &MirFunction,
    eligible: &HashMap<u32, RegClass>,
) -> Vec<BlockLiveness> {
    let mut blocks = Vec::new();
    let mut position = 0usize;
    for (_, block) in function.blocks.iter() {
        let start = position;
        let mut events = Vec::new();
        let mut uses = HashSet::new();
        let mut defs = HashSet::new();
        let mut seen_defs = HashSet::new();

        for statement in &block.statements {
            let accesses = statement_accesses(statement);
            record_block_accesses(&accesses, eligible, &mut uses, &mut defs, &mut seen_defs);
            events.push((position, accesses));
            position += 1;
        }
        let accesses = terminator_accesses(&block.terminator);
        record_block_accesses(&accesses, eligible, &mut uses, &mut defs, &mut seen_defs);
        events.push((position, accesses));
        let end = position;
        position += 1;

        blocks.push(BlockLiveness {
            start,
            end,
            events,
            uses,
            defs,
            live_in: HashSet::new(),
            live_out: HashSet::new(),
            successors: terminator_successors(&block.terminator, function.blocks.len()),
        });
    }
    blocks
}

fn record_block_accesses(
    accesses: &[LocalAccess],
    eligible: &HashMap<u32, RegClass>,
    uses: &mut HashSet<u32>,
    defs: &mut HashSet<u32>,
    seen_defs: &mut HashSet<u32>,
) {
    for access in accesses {
        match access {
            LocalAccess::Use(local) => {
                let raw = local.raw();
                if eligible.contains_key(&raw) && !seen_defs.contains(&raw) {
                    uses.insert(raw);
                }
            }
            LocalAccess::Def(local) => {
                let raw = local.raw();
                if eligible.contains_key(&raw) {
                    seen_defs.insert(raw);
                    defs.insert(raw);
                }
            }
        }
    }
}

fn solve_liveness(blocks: &mut [BlockLiveness]) {
    let mut changed = true;
    while changed {
        changed = false;
        for index in (0..blocks.len()).rev() {
            let mut live_out = HashSet::new();
            for successor in blocks[index].successors.clone() {
                live_out.extend(blocks[successor].live_in.iter().copied());
            }

            let mut live_in = blocks[index].uses.clone();
            for local in &live_out {
                if !blocks[index].defs.contains(local) {
                    live_in.insert(*local);
                }
            }

            if live_in != blocks[index].live_in || live_out != blocks[index].live_out {
                blocks[index].live_in = live_in;
                blocks[index].live_out = live_out;
                changed = true;
            }
        }
    }
}

fn eligible_locals(function: &MirFunction) -> HashMap<u32, RegClass> {
    let mut eligible = HashMap::new();
    for (local_id, local) in function.locals.iter() {
        if let Some(class) = local_reg_class(local) {
            eligible.insert(local_id.raw(), class);
        }
    }
    eligible
}

fn local_reg_class(local: &LocalDecl) -> Option<RegClass> {
    if local.object.is_some() {
        return None;
    }
    match local.ty {
        MirType::I32 | MirType::Pointer { .. } => Some(RegClass::Int),
        MirType::F32 => Some(RegClass::Float),
        MirType::Void => None,
    }
}

fn remove_address_taken_locals(function: &MirFunction, eligible: &mut HashMap<u32, RegClass>) {
    let mut address_taken = HashSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            collect_address_taken_statement(statement, &mut address_taken);
        }
    }
    for local in address_taken {
        eligible.remove(&local.raw());
    }
}

fn collect_address_taken_statement(statement: &Statement, out: &mut HashSet<LocalId>) {
    match statement {
        Statement::Assign { rvalue, .. } => collect_address_taken_rvalue(rvalue, out),
        Statement::Store { .. } | Statement::ZeroInit { .. } => {}
    }
}

fn collect_address_taken_rvalue(rvalue: &Rvalue, out: &mut HashSet<LocalId>) {
    if let Rvalue::AddressOf(place) = rvalue {
        collect_address_taken_place(place, out);
    }
}

fn collect_address_taken_place(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) => {
            out.insert(*local);
        }
        Place::Index { base, .. } => collect_address_taken_place(base, out),
        Place::Global(_) | Place::Deref(_) => {}
    }
}

fn statement_accesses(statement: &Statement) -> Vec<LocalAccess> {
    let mut accesses = Vec::new();
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_rvalue_uses(rvalue, &mut accesses);
            collect_place_definition_or_address_uses(place, &mut accesses);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_uses(address, &mut accesses);
            collect_operand_uses(value, &mut accesses);
        }
        Statement::ZeroInit { place, .. } => collect_place_address_uses(place, &mut accesses),
    }
    accesses
}

fn terminator_accesses(terminator: &Terminator) -> Vec<LocalAccess> {
    let mut accesses = Vec::new();
    match terminator {
        Terminator::SwitchBool { discr, .. } => collect_operand_uses(discr, &mut accesses),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                collect_operand_uses(arg, &mut accesses);
            }
            if let Some(destination) = destination {
                collect_place_definition_or_address_uses(destination, &mut accesses);
            }
        }
        Terminator::Return(Some(value)) => collect_operand_uses(value, &mut accesses),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
    accesses
}

fn collect_rvalue_uses(rvalue: &Rvalue, out: &mut Vec<LocalAccess>) {
    match rvalue {
        Rvalue::Use(operand) => collect_operand_uses(operand, out),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_uses(arg, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_uses(lhs, out);
            collect_operand_uses(rhs, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => collect_place_address_uses(place, out),
    }
}

fn collect_operand_uses(operand: &Operand, out: &mut Vec<LocalAccess>) {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => {
            collect_place_value_uses(place, out);
        }
        Operand::Const(_) => {}
    }
}

fn collect_place_definition_or_address_uses(place: &Place, out: &mut Vec<LocalAccess>) {
    match place {
        Place::Local(local) => out.push(LocalAccess::Def(*local)),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
            collect_place_address_uses(place, out);
        }
    }
}

fn collect_place_value_uses(place: &Place, out: &mut Vec<LocalAccess>) {
    match place {
        Place::Local(local) | Place::Deref(local) => out.push(LocalAccess::Use(*local)),
        Place::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        Place::Global(_) => {}
    }
}

fn collect_place_address_uses(place: &Place, out: &mut Vec<LocalAccess>) {
    match place {
        Place::Deref(local) => out.push(LocalAccess::Use(*local)),
        Place::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        Place::Local(_) | Place::Global(_) => {}
    }
}

fn terminator_successors(terminator: &Terminator, block_count: usize) -> Vec<usize> {
    let mut successors = Vec::new();
    match terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => {
            push_successor(&mut successors, target.raw(), block_count);
        }
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_successor(&mut successors, false_target.raw(), block_count);
            push_successor(&mut successors, true_target.raw(), block_count);
        }
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
    successors
}

fn push_successor(successors: &mut Vec<usize>, raw: u32, block_count: usize) {
    let index = raw as usize;
    if index < block_count && !successors.contains(&index) {
        successors.push(index);
    }
}

fn touch_local(
    local: LocalId,
    position: usize,
    eligible: &HashMap<u32, RegClass>,
    builders: &mut HashMap<u32, IntervalBuilder>,
) {
    touch_local_raw(local.raw(), position, eligible, builders);
}

fn touch_local_raw(
    local: u32,
    position: usize,
    eligible: &HashMap<u32, RegClass>,
    builders: &mut HashMap<u32, IntervalBuilder>,
) {
    if let Some(class) = eligible.get(&local).copied() {
        builders
            .entry(local)
            .and_modify(|builder| {
                builder.start = builder.start.min(position);
                builder.end = builder.end.max(position);
            })
            .or_insert(IntervalBuilder {
                local: LocalId::from_raw(local),
                class,
                start: position,
                end: position,
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::Arena;
    use crate::hir::symbol::{FunctionSig, SymbolId};
    use crate::hir::types::HirType;
    use crate::mir::{BasicBlock, LocalKind, MirBinaryOp, MirUnaryOp};

    #[test]
    fn allocates_scalar_locals_to_callee_saved_registers() {
        let mut locals = Arena::new();
        let x = locals.push(LocalDecl {
            name: Some("x".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Source,
        });
        let y = locals.push(LocalDecl {
            name: Some("y".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Local(y),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(x)))),
            }],
            terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(y))))),
        });
        let function = MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry,
        };
        let assignments = allocate_function_registers(&function);
        assert!(assignments.get(x).is_some());
        assert!(assignments.get(y).is_some());
    }

    #[test]
    fn leaves_address_taken_local_in_memory() {
        let mut locals = Arena::new();
        let x = locals.push(LocalDecl {
            name: Some("x".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Source,
        });
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Local(x),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            }],
            terminator: Terminator::Return(None),
        });
        let function = MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::Void,
            },
            locals,
            blocks,
            entry,
        };
        let assignments = allocate_function_registers(&function);
        assert!(assignments.get(x).is_none());
    }

    #[test]
    fn loop_backedge_extends_live_interval() {
        let mut locals = Arena::new();
        let n = locals.push(LocalDecl {
            name: Some("n".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Source,
        });
        let i = locals.push(LocalDecl {
            name: Some("i".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Source,
        });
        let cmp = locals.push(LocalDecl {
            name: Some("cmp".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        let truthy = locals.push(LocalDecl {
            name: Some("truthy".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        let next_i = locals.push(LocalDecl {
            name: Some("next_i".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });

        let mut blocks = Arena::new();
        let bb0 = blocks.next_id();
        let bb1 = crate::mir::BasicBlockId::from_raw(1);
        let bb2 = crate::mir::BasicBlockId::from_raw(2);
        let bb3 = crate::mir::BasicBlockId::from_raw(3);
        blocks.push(BasicBlock {
            statements: vec![
                Statement::Assign {
                    place: Place::Local(n),
                    rvalue: Rvalue::Use(Operand::Const(crate::hir::types::ConstValue::I32(10))),
                },
                Statement::Assign {
                    place: Place::Local(i),
                    rvalue: Rvalue::Use(Operand::Const(crate::hir::types::ConstValue::I32(0))),
                },
            ],
            terminator: Terminator::Goto(bb1),
        });
        blocks.push(BasicBlock {
            statements: vec![
                Statement::Assign {
                    place: Place::Local(cmp),
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Lt,
                        lhs: Operand::Copy(Box::new(Place::Local(i))),
                        rhs: Operand::Copy(Box::new(Place::Local(n))),
                        ty: crate::hir::types::ScalarType::I32,
                    },
                },
                Statement::Assign {
                    place: Place::Local(truthy),
                    rvalue: Rvalue::Unary {
                        op: MirUnaryOp::Not,
                        arg: Operand::Copy(Box::new(Place::Local(cmp))),
                        ty: crate::hir::types::ScalarType::I32,
                    },
                },
            ],
            terminator: Terminator::SwitchBool {
                discr: Operand::Copy(Box::new(Place::Local(truthy))),
                false_target: bb2,
                true_target: bb3,
            },
        });
        blocks.push(BasicBlock {
            statements: vec![
                Statement::Assign {
                    place: Place::Local(next_i),
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: Operand::Copy(Box::new(Place::Local(i))),
                        rhs: Operand::Const(crate::hir::types::ConstValue::I32(1)),
                        ty: crate::hir::types::ScalarType::I32,
                    },
                },
                Statement::Assign {
                    place: Place::Local(i),
                    rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(next_i)))),
                },
            ],
            terminator: Terminator::Goto(bb1),
        });
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(i))))),
        });

        let function = MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: bb0,
        };
        let intervals = collect_intervals(&function);
        let Some(n_interval) = intervals.iter().find(|interval| interval.local == n) else {
            panic!("n should have a live interval");
        };
        assert!(
            n_interval.end >= 6,
            "n must stay live across the loop backedge, got {n_interval:?}"
        );
    }
}
