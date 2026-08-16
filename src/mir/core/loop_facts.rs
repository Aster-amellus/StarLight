use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::mir::analysis::{Cfg, LoopInfo, NaturalLoop};
use crate::mir::core::cfg::{EdgeRef, terminator_edges};
use crate::mir::core::expr::{address_taken_locals, local_address_is_taken, operand_const_i32};
use crate::mir::core::liveness::LocalLiveness;
use crate::mir::core::visit::{
    statement_defines_local, visit_statement_use_locals, visit_terminator_use_locals,
};
use crate::mir::{BasicBlockId, LocalId, MirFunction, Operand, Place, Statement, Terminator};

/// CFG boundary facts for one closed loop region.
///
/// The region owns a membership set so transforms can share one definition of
/// external entries, explicit exit edges, dedicated exits, and re-entry. A
/// `Return` or `Unreachable` inside the region is recorded separately because
/// it has no CFG edge on which a transform can repair loop-carried state.
#[derive(Debug, Clone)]
pub struct LoopRegion {
    blocks: HashSet<BasicBlockId>,
    entry_edges: Vec<(BasicBlockId, BasicBlockId)>,
    exit_edges: Vec<EdgeRef>,
    has_implicit_exit: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopExitReentry {
    pub reaches_loop_without_preheader: bool,
    pub reaches_preheader: bool,
}

/// Lazily computed function facts used to prove loop-exit observability.
///
/// The combined fact is built only after a candidate reaches an exit proof;
/// multiple candidates in one pass invocation then share both the liveness
/// fixed point and the address-exposure scan.
pub(crate) struct LoopExitFacts {
    liveness: LocalLiveness,
    address_taken: HashSet<LocalId>,
}

/// Scalar values crossing one structurally simplified loop boundary.
///
/// MIR still uses mutable locals, so this is the loop-closed equivalent used
/// by MIR transforms: `carried` values need an entry seed, while every
/// `output` must be reproduced when a rewrite removes or replaces the loop.
/// SSA construction lowers the outputs to explicit loop-exit phis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopValueContract {
    defined: Vec<LocalId>,
    inputs: Vec<LocalId>,
    carried: Vec<LocalId>,
    outputs: Vec<LoopOutput>,
    address_exposed_defs: Vec<LocalId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopOutput {
    local: LocalId,
    exits: Vec<BasicBlockId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopRewriteBoundaryError {
    AddressExposed(LocalId),
    Output(LocalId),
}

/// Proof for a rewrite that retains the original scalar loop as its zero-trip
/// and remainder path.
///
/// The token can be constructed only when every lane-private value is closed
/// within the rewritten region. All other carried values and outputs continue
/// through the untouched scalar path. `outputs` makes the remaining LCSSA-like
/// obligations explicit so the shared control rewriter can prove that its
/// grouped latch or the mandatory scalar header recreates every exit value.
pub(crate) struct ScalarRemainderContract {
    outputs: Vec<LocalId>,
}

/// Proves that removing a loop maps every output and no definition escapes by address.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopEliminationContract;

impl LoopValueContract {
    pub fn analyze(
        function: &MirFunction,
        cfg: &Cfg,
        form: &crate::mir::core::loop_shape::LoopSimplifyForm,
    ) -> Result<Self, CompileError> {
        let facts = LoopExitFacts {
            liveness: LocalLiveness::new(function, cfg),
            address_taken: address_taken_locals(function),
        };
        facts.contract(function, form.region(), form.header())
    }

    pub fn defined(&self) -> &[LocalId] {
        &self.defined
    }

    pub fn inputs(&self) -> &[LocalId] {
        &self.inputs
    }

    pub fn carried(&self) -> &[LocalId] {
        &self.carried
    }

    pub fn outputs(&self) -> &[LoopOutput] {
        &self.outputs
    }

    pub fn has_address_exposed_defs(&self) -> bool {
        !self.address_exposed_defs.is_empty()
    }

    pub fn is_address_exposed(&self, local: LocalId) -> bool {
        self.address_exposed_defs.binary_search(&local).is_ok()
    }

    pub(crate) fn is_rewrite_private(&self, local: LocalId) -> bool {
        self.defined.binary_search(&local).is_ok()
            && !self.is_address_exposed(local)
            && self.carried.binary_search(&local).is_err()
            && self
                .outputs
                .binary_search_by_key(&local, LoopOutput::local)
                .is_err()
    }

    pub fn is_output_at(&self, local: LocalId, exit: BasicBlockId) -> bool {
        self.outputs
            .binary_search_by_key(&local, LoopOutput::local)
            .ok()
            .is_some_and(|index| self.outputs[index].exits.binary_search(&exit).is_ok())
    }

    pub fn is_observable_at(&self, local: LocalId, exit: BasicBlockId) -> bool {
        self.is_address_exposed(local) || self.is_output_at(local, exit)
    }

    pub(crate) fn scalar_remainder_contract(
        &self,
        lane_private: impl IntoIterator<Item = LocalId>,
        exit: BasicBlockId,
    ) -> Result<ScalarRemainderContract, LoopRewriteBoundaryError> {
        if let Some(local) = self.address_exposed_defs.first() {
            return Err(LoopRewriteBoundaryError::AddressExposed(*local));
        }
        for local in lane_private {
            if self.is_output_at(local, exit) {
                return Err(LoopRewriteBoundaryError::Output(local));
            }
        }
        let outputs = self
            .outputs
            .iter()
            .filter(|output| output.exits.binary_search(&exit).is_ok())
            .map(LoopOutput::local)
            .collect();
        Ok(ScalarRemainderContract { outputs })
    }

    pub(crate) fn elimination_contract(
        &self,
        mapped: impl Fn(LocalId) -> bool,
    ) -> Result<LoopEliminationContract, LoopRewriteBoundaryError> {
        if let Some(local) = self.address_exposed_defs.first() {
            return Err(LoopRewriteBoundaryError::AddressExposed(*local));
        }
        if let Some(output) = self.outputs.iter().find(|output| !mapped(output.local)) {
            return Err(LoopRewriteBoundaryError::Output(output.local));
        }
        Ok(LoopEliminationContract)
    }
}

impl ScalarRemainderContract {
    pub(crate) fn outputs(&self) -> &[LocalId] {
        &self.outputs
    }
}

impl LoopOutput {
    pub fn local(&self) -> LocalId {
        self.local
    }

    pub fn exits(&self) -> &[BasicBlockId] {
        &self.exits
    }
}

impl LoopExitFacts {
    pub(crate) fn new(function: &MirFunction, cfg: &Cfg) -> Self {
        Self {
            liveness: LocalLiveness::new(function, cfg),
            address_taken: address_taken_locals(function),
        }
    }

    pub(crate) fn get_or_compute<'a>(
        slot: &'a mut Option<Self>,
        function: &MirFunction,
        cfg: &Cfg,
    ) -> &'a Self {
        slot.get_or_insert_with(|| Self::new(function, cfg))
    }

    pub(crate) fn is_live_at(&self, block: BasicBlockId, local: LocalId) -> bool {
        self.liveness.is_live_in(block, local)
    }

    pub(crate) fn is_address_taken(&self, local: LocalId) -> bool {
        self.address_taken.contains(&local)
    }

    pub(crate) fn contract(
        &self,
        function: &MirFunction,
        region: &LoopRegion,
        header: BasicBlockId,
    ) -> Result<LoopValueContract, CompileError> {
        let mut defined = HashSet::new();
        let mut used = HashSet::new();
        for block_id in region.blocks() {
            let block = function
                .blocks
                .get(*block_id)
                .ok_or_else(|| CompileError::new("internal error: invalid MIR loop block"))?;
            for statement in &block.statements {
                if let Statement::Assign {
                    place: Place::Local(local),
                    ..
                }
                | Statement::ZeroInit {
                    place: Place::Local(local),
                    ..
                } = statement
                {
                    defined.insert(*local);
                }
                visit_statement_use_locals(statement, &mut |local| {
                    used.insert(local);
                });
            }
            if let Terminator::Call {
                destination: Some(Place::Local(local)),
                ..
            } = &block.terminator
            {
                defined.insert(*local);
            }
            visit_terminator_use_locals(&block.terminator, &mut |local| {
                used.insert(local);
            });
        }

        let mut inputs = used.difference(&defined).copied().collect::<Vec<LocalId>>();
        let mut carried = defined
            .iter()
            .copied()
            .filter(|local| self.is_live_at(header, *local))
            .collect::<Vec<_>>();
        let mut outputs = defined
            .iter()
            .copied()
            .filter_map(|local| {
                let mut exits = region
                    .exit_successors()
                    .into_iter()
                    .filter(|exit| self.is_live_at(*exit, local))
                    .collect::<Vec<_>>();
                exits.sort_by_key(|block| block.raw());
                (!exits.is_empty()).then_some(LoopOutput { local, exits })
            })
            .collect::<Vec<_>>();
        let mut address_exposed_defs = defined
            .iter()
            .copied()
            .filter(|local| self.is_address_taken(*local))
            .collect::<Vec<_>>();
        let mut defined = defined.into_iter().collect::<Vec<_>>();

        defined.sort_by_key(|local| local.raw());
        inputs.sort_by_key(|local| local.raw());
        carried.sort_by_key(|local| local.raw());
        outputs.sort_by_key(|output| output.local.raw());
        address_exposed_defs.sort_by_key(|local| local.raw());
        Ok(LoopValueContract {
            defined,
            inputs,
            carried,
            outputs,
            address_exposed_defs,
        })
    }
}

impl LoopRegion {
    pub fn analyze(
        function: &MirFunction,
        cfg: &Cfg,
        blocks: impl IntoIterator<Item = BasicBlockId>,
    ) -> Option<Self> {
        let blocks = blocks.into_iter().collect::<HashSet<_>>();
        let mut entry_edges = Vec::new();
        let mut exit_edges = Vec::new();
        let mut has_implicit_exit = false;

        for block_id in &blocks {
            let block = function.blocks.get(*block_id)?;
            entry_edges.extend(
                cfg.predecessors(*block_id)
                    .iter()
                    .filter(|predecessor| !blocks.contains(predecessor))
                    .map(|predecessor| (*predecessor, *block_id)),
            );
            exit_edges.extend(
                terminator_edges(*block_id, &block.terminator)
                    .into_iter()
                    .filter(|edge| !blocks.contains(&edge.to)),
            );
            has_implicit_exit |= matches!(
                block.terminator,
                Terminator::Return(_) | Terminator::Unreachable
            );
        }

        entry_edges.sort_by_key(|(from, to)| (from.raw(), to.raw()));
        entry_edges.dedup();
        exit_edges.sort();
        Some(Self {
            blocks,
            entry_edges,
            exit_edges,
            has_implicit_exit,
        })
    }

    pub fn from_natural_loop(
        function: &MirFunction,
        cfg: &Cfg,
        natural_loop: &NaturalLoop,
    ) -> Option<Self> {
        Self::analyze(function, cfg, natural_loop.blocks.iter().copied())
    }

    pub fn blocks(&self) -> &HashSet<BasicBlockId> {
        &self.blocks
    }

    pub fn exit_edges(&self) -> &[EdgeRef] {
        &self.exit_edges
    }

    pub fn exit_successors(&self) -> Vec<BasicBlockId> {
        let mut exits = self
            .exit_edges
            .iter()
            .map(|edge| edge.to)
            .collect::<Vec<_>>();
        exits.sort_by_key(|block| block.raw());
        exits.dedup();
        exits
    }

    pub fn dedicated_exits(&self, cfg: &Cfg) -> Option<Vec<BasicBlockId>> {
        let exits = self.exit_successors();
        if exits.is_empty() || !self.explicit_exits_are_dedicated(cfg) {
            return None;
        }
        Some(exits)
    }

    pub fn explicit_exits_are_dedicated(&self, cfg: &Cfg) -> bool {
        self.exit_successors().iter().all(|exit| {
            cfg.predecessors(*exit)
                .iter()
                .all(|predecessor| self.blocks.contains(predecessor))
        })
    }

    pub fn has_single_external_entry(
        &self,
        header: BasicBlockId,
        preheader: Option<BasicBlockId>,
    ) -> bool {
        match preheader {
            Some(preheader) => self.entry_edges.as_slice() == [(preheader, header)],
            None => self.entry_edges.is_empty(),
        }
    }

    pub fn exit_reentry(&self, cfg: &Cfg, preheader: BasicBlockId) -> LoopExitReentry {
        let mut reentry = LoopExitReentry::default();
        for exit in self.exit_successors() {
            let mut stack = vec![exit];
            let mut visited = HashSet::new();
            while let Some(block) = stack.pop() {
                if !visited.insert(block) {
                    continue;
                }
                if block == preheader {
                    reentry.reaches_preheader = true;
                    continue;
                }
                if self.blocks.contains(&block) {
                    reentry.reaches_loop_without_preheader = true;
                    return reentry;
                }
                stack.extend(cfg.successors(block).iter().copied());
            }
        }
        reentry
    }

    pub fn has_only_header_exit(
        &self,
        header: BasicBlockId,
        expected_exit: Option<BasicBlockId>,
    ) -> bool {
        !self.has_implicit_exit
            && self
                .exit_edges
                .iter()
                .all(|edge| edge.from == header && expected_exit.is_none_or(|exit| edge.to == exit))
    }
}

pub fn loop_local_def_counts(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<HashMap<LocalId, usize>, CompileError> {
    let mut counts = HashMap::new();
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid MIR loop block"))?;
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, .. }
                | Statement::StorePointer { place, .. }
                | Statement::ZeroInit { place, .. } => {
                    count_place_definition(place, &mut counts);
                }
                Statement::Store { .. } => {}
            }
        }
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &block.terminator
        {
            count_place_definition(destination, &mut counts);
        }
    }
    Ok(counts)
}

/// Returns whether `local` has a direct definition in `blocks`.
///
/// Missing blocks conservatively count as definitions because callers use this
/// query to prove that a scalar remains stable across a loop region.
pub fn local_defined_in_blocks(
    function: &MirFunction,
    blocks: &HashSet<BasicBlockId>,
    local: LocalId,
) -> bool {
    blocks.iter().any(|block_id| {
        function.blocks.get(*block_id).is_none_or(|block| {
            block
                .statements
                .iter()
                .any(|statement| statement_defines_local(statement, local))
                || matches!(
                    &block.terminator,
                    Terminator::Call {
                        destination: Some(Place::Local(destination)),
                        ..
                    } if *destination == local
                )
        })
    })
}

/// Collects locals assigned directly in `blocks`, including call results.
///
/// Indexed writes are memory effects rather than definitions of their address
/// locals. Missing blocks reject the query instead of weakening invariance.
pub fn assigned_locals_in_blocks(
    function: &MirFunction,
    blocks: &HashSet<BasicBlockId>,
) -> Option<HashSet<LocalId>> {
    let mut assigned = HashSet::new();
    for block_id in blocks {
        let block = function.blocks.get(*block_id)?;
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                assigned.insert(*local);
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        {
            assigned.insert(*local);
        }
    }
    Some(assigned)
}

pub fn i32_operand_is_loop_invariant(operand: &Operand, assigned: &HashSet<LocalId>) -> bool {
    operand_const_i32(operand).is_some()
        || matches!(
            operand,
            Operand::Copy(place)
                if matches!(place.as_ref(), Place::Local(local) if !assigned.contains(local))
        )
}

/// Proves that an i32 operand retains one value throughout a loop region.
///
/// A direct-definition check is insufficient for mutable MIR locals: an
/// address-exposed local may also be changed through a pointer without a
/// syntactic definition of that local in the loop.
pub fn i32_operand_is_loop_stable(
    function: &MirFunction,
    operand: &Operand,
    assigned: &HashSet<LocalId>,
) -> bool {
    operand_const_i32(operand).is_some()
        || matches!(
            operand,
            Operand::Copy(place)
                if matches!(
                    place.as_ref(),
                    Place::Local(local)
                        if !assigned.contains(local) && !local_address_is_taken(function, *local)
                )
        )
}

pub fn loop_contains_call(function: &MirFunction, loop_blocks: &HashSet<BasicBlockId>) -> bool {
    loop_blocks.iter().any(|block_id| {
        function
            .blocks
            .get(*block_id)
            .is_some_and(|block| matches!(block.terminator, Terminator::Call { .. }))
    })
}

pub fn is_innermost_loop(loops: &LoopInfo, natural_loop: &NaturalLoop) -> bool {
    let blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    !loops.loops.iter().any(|candidate| {
        candidate.header != natural_loop.header
            && blocks.contains(&candidate.header)
            && candidate.blocks.iter().all(|block| blocks.contains(block))
    })
}

pub fn count_place_definition(place: &Place, counts: &mut HashMap<LocalId, usize>) {
    match place {
        Place::Local(local) => {
            *counts.entry(*local).or_insert(0) += 1;
        }
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            count_place_definition(base, counts)
        }
        Place::Global(_) | Place::Deref(_) => {}
    }
}
