use std::collections::HashSet;

use crate::mir::analysis::Cfg;
use crate::mir::core::visit::{visit_statement_use_locals, visit_terminator_use_locals};
use crate::mir::{BasicBlockId, LocalId, MirFunction, MirType, Place, Statement, Terminator};

pub(crate) const LOOP_INTEGER_PRESSURE_LIMIT: usize = 20;

pub(crate) fn loop_integer_pressure_fits(existing: usize, additional: usize) -> bool {
    existing.saturating_add(additional) <= LOOP_INTEGER_PRESSURE_LIMIT
}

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
    peak_register_pressure(function, cfg, measured_blocks).integer
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RegisterPressure {
    pub(crate) integer: usize,
    pub(crate) float: usize,
}

/// Returns the peak simultaneously live MIR values by register class.
pub(crate) fn peak_register_pressure(
    function: &MirFunction,
    cfg: &Cfg,
    measured_blocks: &HashSet<BasicBlockId>,
) -> RegisterPressure {
    LocalLiveness::new(function, cfg).peak_in_blocks(function, measured_blocks)
}

/// Reusable whole-function scalar-local liveness.
///
/// The same fixed point serves loop-closed live-out queries and MIR
/// integer-pressure gates. A call's arguments are uses in the call block and
/// its destination is a definition before the normal successor, so an
/// incoming destination value remains live only when an argument reads it.
/// Every query must use the same, still-unmodified function and CFG that were
/// supplied to [`LocalLiveness::new`].
pub(crate) struct LocalLiveness {
    liveness: Vec<BlockLocalLiveness>,
}

impl LocalLiveness {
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

    pub(crate) fn is_live_in(&self, block: BasicBlockId, local: LocalId) -> bool {
        self.liveness
            .get(block.raw() as usize)
            .is_none_or(|data| data.live_in.contains(&local))
    }

    pub(crate) fn peak_in_blocks(
        &self,
        function: &MirFunction,
        measured_blocks: &HashSet<BasicBlockId>,
    ) -> RegisterPressure {
        let mut peak = RegisterPressure::default();
        for block_id in measured_blocks {
            let Some(block) = function.blocks.get(*block_id) else {
                continue;
            };
            let Some(data) = self.liveness.get(block_id.raw() as usize) else {
                continue;
            };
            let mut live = data.live_out.clone();
            apply_terminator_liveness(&block.terminator, &mut live);
            peak.include(live_pressure(function, &live));
            for statement in block.statements.iter().rev() {
                if let Some(local) = statement_defined_local(statement) {
                    live.remove(&local);
                }
                visit_statement_use_locals(statement, &mut |local| {
                    live.insert(local);
                });
                peak.include(live_pressure(function, &live));
            }
        }
        peak
    }
}

impl RegisterPressure {
    fn include(&mut self, other: Self) {
        self.integer = self.integer.max(other.integer);
        self.float = self.float.max(other.float);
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

fn live_pressure(function: &MirFunction, live: &HashSet<LocalId>) -> RegisterPressure {
    let mut pressure = RegisterPressure::default();
    for local in live {
        match function.locals.get(*local).map(|decl| decl.ty) {
            Some(MirType::I32 | MirType::Pointer { .. }) => pressure.integer += 1,
            Some(MirType::F32) => pressure.float += 1,
            Some(MirType::Void) | None => {}
        }
    }
    pressure
}

#[cfg(test)]
mod tests {
    use crate::collection::Arena;
    use crate::hir::{FunctionSig, HirType, SymbolId};
    use crate::mir::{
        BasicBlock, BasicBlockId, LocalDecl, MirFunction, MirType, Operand, Place, Terminator,
    };

    use crate::mir::analysis::Cfg;

    use super::LocalLiveness;

    #[test]
    fn call_destination_kills_the_incoming_value_after_argument_reads() {
        let mut locals = Arena::new();
        let value = locals.push(LocalDecl::named_temp("value", MirType::I32));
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

        let cfg = Cfg::new(&function);
        let liveness = LocalLiveness::new(&function, &cfg);
        assert!(!liveness.is_live_in(function.entry, value));

        let Some(entry) = function.blocks.get_mut(function.entry) else {
            panic!("missing entry block");
        };
        let Terminator::Call { args, .. } = &mut entry.terminator else {
            panic!("expected call entry");
        };
        args.push(Operand::Copy(Box::new(Place::Local(value))));
        let cfg = Cfg::new(&function);
        let liveness = LocalLiveness::new(&function, &cfg);
        assert!(liveness.is_live_in(function.entry, value));
    }
}
