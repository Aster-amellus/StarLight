use std::collections::HashSet;

use crate::mir::analysis::Cfg;
use crate::mir::core::cfg::unique_terminator_successors;
use crate::mir::core::visit::{visit_statement_use_locals, visit_terminator_use_locals};
use crate::mir::{BasicBlockId, LocalId, MirFunction, MirType, Place, Statement, Terminator};

#[derive(Clone, Default, PartialEq, Eq)]
struct BlockLocalLiveness {
    uses: HashSet<LocalId>,
    defs: HashSet<LocalId>,
    live_in: HashSet<LocalId>,
    live_out: HashSet<LocalId>,
}

/// Returns the peak number of simultaneously live integer or pointer locals.
///
/// Loop transforms use this MIR-level estimate as a conservative admission
/// gate before they lengthen live ranges. It is not a replacement for the
/// backend allocator: final assembly must still be checked for spills.
pub(crate) fn peak_integer_pressure(
    function: &MirFunction,
    cfg: &Cfg,
    measured_blocks: &HashSet<BasicBlockId>,
) -> usize {
    IntegerPressureAnalysis::new(function, cfg).peak_in_blocks(function, measured_blocks)
}

/// Reports whether the incoming value of `local` can be read before a
/// path-local definition on any path starting at `start`.
///
/// This is the MIR equivalent of asking whether a loop-defined scalar is live
/// through an exit. A call destination defines its local after evaluating the
/// call arguments and before control reaches the normal target.
pub(crate) fn local_read_before_definition_from(
    function: &MirFunction,
    start: BasicBlockId,
    local: LocalId,
) -> bool {
    let mut worklist = vec![start];
    let mut visited = HashSet::new();
    while let Some(block_id) = worklist.pop() {
        if !visited.insert(block_id) {
            continue;
        }
        let Some(block) = function.blocks.get(block_id) else {
            return true;
        };
        let mut defined = false;
        for statement in &block.statements {
            let mut reads_local = false;
            visit_statement_use_locals(statement, &mut |used| reads_local |= used == local);
            if reads_local {
                return true;
            }
            if statement_defined_local(statement) == Some(local) {
                defined = true;
                break;
            }
        }
        if defined {
            continue;
        }

        let mut reads_local = false;
        visit_terminator_use_locals(&block.terminator, &mut |used| reads_local |= used == local);
        if reads_local {
            return true;
        }
        if terminator_defined_local(&block.terminator) == Some(local) {
            continue;
        }
        worklist.extend(unique_terminator_successors(&block.terminator));
    }
    false
}

/// Reusable whole-function liveness behind MIR integer-pressure gates.
///
/// Building live-in/live-out sets requires a fixed point over the complete
/// CFG, while measuring another loop only needs a local reverse walk. Passes
/// with multiple candidates should build this once and query each region.
/// Every query must use the same, still-unmodified function and CFG that were
/// supplied to [`IntegerPressureAnalysis::new`].
pub(crate) struct IntegerPressureAnalysis {
    liveness: Vec<BlockLocalLiveness>,
}

impl IntegerPressureAnalysis {
    pub(crate) fn new(function: &MirFunction, cfg: &Cfg) -> Self {
        let mut liveness = function
            .blocks
            .iter()
            .map(|(_, block)| {
                let mut data = BlockLocalLiveness::default();
                for statement in &block.statements {
                    let mut uses = Vec::new();
                    visit_statement_use_locals(statement, &mut |local| uses.push(local));
                    for local in uses {
                        if !data.defs.contains(&local) {
                            data.uses.insert(local);
                        }
                    }
                    if let Some(local) = statement_defined_local(statement) {
                        data.defs.insert(local);
                    }
                }
                let mut uses = Vec::new();
                visit_terminator_use_locals(&block.terminator, &mut |local| uses.push(local));
                for local in uses {
                    if !data.defs.contains(&local) {
                        data.uses.insert(local);
                    }
                }
                if let Some(local) = terminator_defined_local(&block.terminator) {
                    data.defs.insert(local);
                }
                data
            })
            .collect::<Vec<_>>();
        let block_ids = function
            .blocks
            .iter()
            .map(|(block_id, _)| block_id)
            .collect::<Vec<_>>();

        loop {
            let mut changed = false;
            for block_id in block_ids.iter().rev().copied() {
                let index = block_id.raw() as usize;
                let mut live_out = HashSet::new();
                for successor in cfg.successors(block_id) {
                    if let Some(successor_data) = liveness.get(successor.raw() as usize) {
                        live_out.extend(successor_data.live_in.iter().copied());
                    }
                }
                let mut live_in = liveness[index].uses.clone();
                live_in.extend(
                    live_out
                        .iter()
                        .filter(|local| !liveness[index].defs.contains(local))
                        .copied(),
                );
                if live_in != liveness[index].live_in || live_out != liveness[index].live_out {
                    liveness[index].live_in = live_in;
                    liveness[index].live_out = live_out;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Self { liveness }
    }

    pub(crate) fn peak_in_blocks(
        &self,
        function: &MirFunction,
        measured_blocks: &HashSet<BasicBlockId>,
    ) -> usize {
        let mut peak = 0;
        for block_id in measured_blocks {
            let Some(block) = function.blocks.get(*block_id) else {
                continue;
            };
            let Some(data) = self.liveness.get(block_id.raw() as usize) else {
                continue;
            };
            let mut live = data.live_out.clone();
            apply_terminator_liveness(&block.terminator, &mut live);
            peak = peak.max(integer_live_count(function, &live));
            for statement in block.statements.iter().rev() {
                if let Some(local) = statement_defined_local(statement) {
                    live.remove(&local);
                }
                visit_statement_use_locals(statement, &mut |local| {
                    live.insert(local);
                });
                peak = peak.max(integer_live_count(function, &live));
            }
        }
        peak
    }
}

fn apply_terminator_liveness(terminator: &Terminator, live: &mut HashSet<LocalId>) {
    if let Some(local) = terminator_defined_local(terminator) {
        live.remove(&local);
    }
    visit_terminator_use_locals(terminator, &mut |local| {
        live.insert(local);
    });
}

fn statement_defined_local(statement: &Statement) -> Option<LocalId> {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(local),
            ..
        } => Some(*local),
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => None,
    }
}

fn terminator_defined_local(terminator: &Terminator) -> Option<LocalId> {
    match terminator {
        Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } => Some(*local),
        Terminator::Goto(_)
        | Terminator::SwitchBool { .. }
        | Terminator::SwitchInt { .. }
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    }
}

fn integer_live_count(function: &MirFunction, live: &HashSet<LocalId>) -> usize {
    live.iter()
        .filter(|local| {
            function
                .locals
                .get(**local)
                .is_some_and(|decl| matches!(decl.ty, MirType::I32 | MirType::Pointer { .. }))
        })
        .count()
}

#[cfg(test)]
mod tests {
    use crate::collection::Arena;
    use crate::hir::{FunctionSig, HirType, SymbolId};
    use crate::mir::{
        BasicBlock, BasicBlockId, LocalDecl, LocalKind, MirFunction, MirType, Operand, Place,
        Terminator,
    };

    use super::local_read_before_definition_from;

    #[test]
    fn call_destination_kills_the_incoming_value_after_argument_reads() {
        let mut locals = Arena::new();
        let value = locals.push(LocalDecl {
            name: Some("value".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        let mut blocks = Arena::new();
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Call {
                callee: SymbolId::from_raw(1),
                args: Vec::new(),
                destination: Some(Place::Local(value)),
                target: BasicBlockId::from_raw(1),
            },
        });
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
        });
        let mut function = MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        };

        assert!(!local_read_before_definition_from(
            &function,
            function.entry,
            value
        ));

        let Some(entry) = function.blocks.get_mut(function.entry) else {
            panic!("missing entry block");
        };
        let Terminator::Call { args, .. } = &mut entry.terminator else {
            panic!("expected call entry");
        };
        args.push(Operand::Copy(Box::new(Place::Local(value))));
        assert!(local_read_before_definition_from(
            &function,
            function.entry,
            value
        ));
    }
}
