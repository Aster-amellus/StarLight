use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::alias::{AliasFacts, MemoryClobber, MemoryKey};
use crate::mir::analysis::memory_ssa::{MemoryAccessKind, MemorySsaLite};
use crate::mir::core::scalar_transfer::{ScalarBlockTransfer, ScalarValueId};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateKey {
    Memory(MemoryKey),
}

/// One scalar state value and its exact next-iteration expression.
///
/// Discovery is syntactic and does not authorize loop rewriting. Consumers
/// must additionally prove the loop boundary, live-out, and arithmetic rules
/// required by their transform.
pub struct LoopTransition {
    state: StateKey,
    result: LocalId,
    write_place: Place,
    write_statement: usize,
    state_input: ScalarValueId,
    next: ScalarValueId,
    transfer: ScalarBlockTransfer,
}

impl LoopTransition {
    pub fn analyze_block(
        function: &MirFunction,
        block: BasicBlockId,
        alias: &AliasFacts,
    ) -> Vec<Self> {
        let Some(block) = function.blocks.get(block) else {
            return Vec::new();
        };
        let mut transitions = Vec::new();
        let mut segment_start = 0;
        for (index, statement) in block.statements.iter().enumerate() {
            let Statement::Assign { place, rvalue } = statement else {
                segment_start = index + 1;
                continue;
            };
            if matches!(place, Place::Local(_)) {
                continue;
            }
            if let Some(transition) = Self::memory_transition(
                function,
                &block.statements[segment_start..index],
                index,
                place,
                rvalue,
                alias,
            ) {
                transitions.push(transition);
            }
            segment_start = index + 1;
        }
        transitions
    }

    pub fn state(&self) -> &StateKey {
        &self.state
    }

    pub fn result(&self) -> LocalId {
        self.result
    }

    pub fn write_place(&self) -> &Place {
        &self.write_place
    }

    pub fn write_statement(&self) -> usize {
        self.write_statement
    }

    pub fn has_isolated_memory_state(
        &self,
        memory: &MemorySsaLite,
        natural_loop: &NaturalLoop,
    ) -> bool {
        let StateKey::Memory(state) = &self.state;
        let mut reads = 0;
        let mut writes = 0;
        for block in &natural_loop.blocks {
            let Some(accesses) = memory.accesses_in_block(*block) else {
                return false;
            };
            for access in accesses {
                match &access.kind {
                    MemoryAccessKind::Use {
                        key: Some(MemoryKey::Local(_)),
                        ..
                    } => {}
                    MemoryAccessKind::Use { key: Some(key), .. } if key == state => reads += 1,
                    MemoryAccessKind::Def {
                        clobber:
                            MemoryClobber::Exact {
                                key: MemoryKey::Local(_),
                                clobbers_unknown: false,
                                ..
                            },
                    } => {}
                    MemoryAccessKind::Def {
                        clobber:
                            MemoryClobber::Exact {
                                key,
                                clobbers_unknown: false,
                                ..
                            },
                    } if key == state => writes += 1,
                    _ => return false,
                }
            }
        }
        reads == 1 && writes == 1
    }

    pub(crate) fn root(&self) -> ScalarValueId {
        self.next
    }

    pub(crate) fn constant(&self, value: ScalarValueId) -> Option<i32> {
        self.transfer.constant(value)
    }

    pub(crate) fn binary(
        &self,
        value: ScalarValueId,
        op: MirBinaryOp,
    ) -> Option<(ScalarValueId, ScalarValueId)> {
        self.transfer.binary(value, op)
    }

    pub(crate) fn is_state_input(&self, value: ScalarValueId) -> bool {
        value == self.state_input
    }

    fn memory_transition(
        function: &MirFunction,
        statements: &[Statement],
        write_statement: usize,
        write_place: &Place,
        rvalue: &Rvalue,
        alias: &AliasFacts,
    ) -> Option<Self> {
        let Rvalue::Use(Operand::Copy(result)) = rvalue else {
            return None;
        };
        let Place::Local(result) = result.as_ref() else {
            return None;
        };
        let state = alias
            .precise_place_key(write_place)
            .or_else(|| alias.exact_place_key(write_place))?;
        let transfer =
            ScalarBlockTransfer::analyze_statements_with_memory_inputs(function, statements)?;
        let next = transfer.output(*result)?;
        let state_input = transfer.memory_inputs().find_map(|operand| {
            let matches_state = copied_place(operand)
                .and_then(|place| {
                    alias
                        .precise_place_key(place)
                        .or_else(|| alias.exact_place_key(place))
                })
                .as_ref()
                == Some(&state);
            matches_state
                .then(|| transfer.memory_input_value(operand))
                .flatten()
        });
        let state_input = state_input?;
        transfer.depends_on(next, state_input).then(|| Self {
            state: StateKey::Memory(state),
            result: *result,
            write_place: write_place.clone(),
            write_statement,
            state_input,
            next,
            transfer,
        })
    }
}

fn copied_place(operand: &Operand) -> Option<&Place> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    Some(place)
}
