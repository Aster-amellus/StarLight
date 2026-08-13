//! Forward data-flow facts for the static definition reaching a MIR program point.
//!
//! A `Unique` result identifies one static definition on every path to one
//! point. It does not prove that two points observe the same dynamic value:
//! the same statement can execute again through a loop backedge. Consumers
//! that need cross-point value equality must additionally prove that the
//! definition cannot be re-executed or clobbered between those points.

use std::collections::HashSet;

use crate::mir::analysis::alias::{AliasFacts, MemoryClobber};
use crate::mir::analysis::Cfg;
use crate::mir::core::expr::address_taken_plain_locals;
use crate::mir::core::visit::{
    function_contains_move, statement_def_place, visit_statement_read_places,
    visit_terminator_read_places,
};
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, MirType, Place, Rvalue, Statement, Terminator,
};

const ITERATION_FACTOR: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProgramPoint {
    pub block: BasicBlockId,
    /// Number of statements that have executed in `block`.
    pub statement_boundary: usize,
}

impl ProgramPoint {
    pub const fn new(block: BasicBlockId, statement_boundary: usize) -> Self {
        Self {
            block,
            statement_boundary,
        }
    }

    pub const fn block_entry(block: BasicBlockId) -> Self {
        Self::new(block, 0)
    }

    pub const fn before_statement(block: BasicBlockId, statement: usize) -> Self {
        Self::new(block, statement)
    }

    pub const fn after_statement(block: BasicBlockId, statement: usize) -> Self {
        Self::new(block, statement.saturating_add(1))
    }

    pub const fn before_terminator(block: BasicBlockId, statement_count: usize) -> Self {
        Self::new(block, statement_count)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DefSite {
    pub local: LocalId,
    pub location: DefLocation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DefLocation {
    Statement {
        block: BasicBlockId,
        statement: usize,
    },
    /// A call destination becomes defined on the call's outgoing edge. Call
    /// arguments therefore still observe the origin before this definition.
    Call {
        block: BasicBlockId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachingOrigin {
    EntryParam(LocalId),
    InitialZero(LocalId),
    Unique(DefSite),
    Conflict,
    Unknown(ReachingUnknown),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachingUnknown {
    UnsupportedLocal,
    IndirectClobber,
    Unreachable,
    InvalidPoint,
    ContainsMove,
    AnalysisBudget,
}

#[derive(Debug, Clone)]
pub struct ReachingDefinitionAnalysis {
    block_boundaries: Vec<Option<Vec<Vec<ReachingOrigin>>>>,
    complete: bool,
    incomplete_reason: Option<ReachingUnknown>,
    value_uses: Vec<Vec<ProgramPoint>>,
}

impl ReachingDefinitionAnalysis {
    pub fn new(function: &MirFunction, cfg: &Cfg, alias: &AliasFacts) -> Self {
        let value_uses = collect_value_uses(function);
        if function_contains_move(function) {
            return Self {
                block_boundaries: vec![None; function.blocks.len()],
                complete: false,
                incomplete_reason: Some(ReachingUnknown::ContainsMove),
                value_uses,
            };
        }

        let seed = initial_state(function);
        let exposed = address_taken_plain_locals(function);
        let mut block_entries = vec![None; function.blocks.len()];
        let mut block_exits = vec![None; function.blocks.len()];
        let max_iterations = function
            .blocks
            .len()
            .saturating_mul(function.locals.len().saturating_add(1))
            .saturating_mul(ITERATION_FACTOR)
            .max(1);
        let mut iterations = 0usize;
        let mut complete = true;
        while iterations < max_iterations {
            iterations = iterations.saturating_add(1);
            let mut changed = false;
            for (block_id, block) in function.blocks.iter() {
                let incoming = block_in_state(function, cfg, block_id, &seed, &block_exits);
                if block_entries.get(block_id.raw() as usize) != Some(&incoming) {
                    if let Some(entry) = block_entries.get_mut(block_id.raw() as usize) {
                        *entry = incoming.clone();
                    }
                    changed = true;
                }
                let outgoing =
                    incoming.map(|state| transfer_block(block_id, block, state, alias, &exposed));
                if block_exits.get(block_id.raw() as usize) != Some(&outgoing) {
                    if let Some(exit) = block_exits.get_mut(block_id.raw() as usize) {
                        *exit = outgoing;
                    }
                    changed = true;
                }
            }
            if !changed {
                complete = true;
                break;
            }
            complete = false;
        }

        Self {
            block_boundaries: compute_block_boundaries(function, &block_entries, alias, &exposed),
            complete,
            incomplete_reason: (!complete).then_some(ReachingUnknown::AnalysisBudget),
            value_uses,
        }
    }

    pub const fn is_complete(&self) -> bool {
        self.complete
    }

    pub fn origin_at(
        &self,
        function: &MirFunction,
        local: LocalId,
        point: ProgramPoint,
    ) -> ReachingOrigin {
        if !self.complete {
            return ReachingOrigin::Unknown(
                self.incomplete_reason
                    .unwrap_or(ReachingUnknown::AnalysisBudget),
            );
        }
        if !supported_local(function, local) {
            return ReachingOrigin::Unknown(ReachingUnknown::UnsupportedLocal);
        }
        let Some(block) = function.blocks.get(point.block) else {
            return ReachingOrigin::Unknown(ReachingUnknown::InvalidPoint);
        };
        if point.statement_boundary > block.statements.len() {
            return ReachingOrigin::Unknown(ReachingUnknown::InvalidPoint);
        }
        let Some(Some(boundaries)) = self.block_boundaries.get(point.block.raw() as usize) else {
            return ReachingOrigin::Unknown(ReachingUnknown::Unreachable);
        };
        let Some(state) = boundaries.get(point.statement_boundary) else {
            return ReachingOrigin::Unknown(ReachingUnknown::InvalidPoint);
        };
        state
            .get(local.raw() as usize)
            .copied()
            .unwrap_or(ReachingOrigin::Unknown(ReachingUnknown::UnsupportedLocal))
    }

    pub fn definition_reaches(
        &self,
        function: &MirFunction,
        def_site: DefSite,
        point: ProgramPoint,
    ) -> bool {
        self.origin_at(function, def_site.local, point) == ReachingOrigin::Unique(def_site)
    }

    pub fn definition_rvalue<'a>(
        &self,
        function: &'a MirFunction,
        def_site: DefSite,
    ) -> Option<&'a Rvalue> {
        let DefLocation::Statement { block, statement } = def_site.location else {
            return None;
        };
        let Some(block) = function.blocks.get(block) else {
            return None;
        };
        let Some(Statement::Assign {
            place: Place::Local(local),
            rvalue,
        }) = block.statements.get(statement)
        else {
            return None;
        };
        (*local == def_site.local).then_some(rvalue)
    }

    pub fn value_use_points(&self, local: LocalId) -> &[ProgramPoint] {
        self.value_uses
            .get(local.raw() as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn all_value_uses_reached_by(&self, function: &MirFunction, def_site: DefSite) -> bool {
        self.value_use_points(def_site.local)
            .iter()
            .copied()
            .all(|point| self.definition_reaches(function, def_site, point))
    }
}

fn block_in_state(
    function: &MirFunction,
    cfg: &Cfg,
    block: BasicBlockId,
    seed: &[ReachingOrigin],
    exits: &[Option<Vec<ReachingOrigin>>],
) -> Option<Vec<ReachingOrigin>> {
    let mut incoming = (block == function.entry).then(|| seed.to_vec());
    for pred in cfg.predecessors(block) {
        let Some(Some(pred_state)) = exits.get(pred.raw() as usize) else {
            continue;
        };
        incoming = Some(match incoming {
            Some(current) => join_states(&current, pred_state),
            None => pred_state.clone(),
        });
    }
    incoming
}

fn initial_state(function: &MirFunction) -> Vec<ReachingOrigin> {
    function
        .locals
        .iter()
        .map(|(local, decl)| {
            if !supported_type(decl.ty) || decl.object.is_some() {
                ReachingOrigin::Unknown(ReachingUnknown::UnsupportedLocal)
            } else if decl.kind == crate::mir::LocalKind::Param {
                ReachingOrigin::EntryParam(local)
            } else {
                ReachingOrigin::InitialZero(local)
            }
        })
        .collect()
}

fn supported_local(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_none() && supported_type(decl.ty))
}

fn supported_type(ty: MirType) -> bool {
    matches!(ty, MirType::I32 | MirType::F32 | MirType::Pointer { .. })
}

fn transfer_block(
    block_id: BasicBlockId,
    block: &crate::mir::BasicBlock,
    mut state: Vec<ReachingOrigin>,
    alias: &AliasFacts,
    exposed: &HashSet<LocalId>,
) -> Vec<ReachingOrigin> {
    for (statement_index, statement) in block.statements.iter().enumerate() {
        transfer_statement_at(
            block_id,
            statement_index,
            statement,
            &mut state,
            alias,
            exposed,
        );
    }
    transfer_terminator(block_id, &block.terminator, &mut state, alias, exposed);
    state
}

fn transfer_terminator(
    block_id: BasicBlockId,
    terminator: &Terminator,
    state: &mut [ReachingOrigin],
    alias: &AliasFacts,
    exposed: &HashSet<LocalId>,
) {
    if let Terminator::Call { destination, .. } = terminator {
        for local in exposed {
            write_state(
                state,
                *local,
                ReachingOrigin::Unknown(ReachingUnknown::IndirectClobber),
            );
        }
        if let Some(destination) = destination {
            if !matches!(destination, Place::Local(_)) {
                clobber_exposed(alias.place_clobber(destination), alias, exposed, state);
            }
            if let Place::Local(local) = destination {
                define_local(state, *local, DefLocation::Call { block: block_id });
            }
        }
    }
}

fn compute_block_boundaries(
    function: &MirFunction,
    entries: &[Option<Vec<ReachingOrigin>>],
    alias: &AliasFacts,
    exposed: &HashSet<LocalId>,
) -> Vec<Option<Vec<Vec<ReachingOrigin>>>> {
    let mut out = vec![None; function.blocks.len()];
    for (block_id, block) in function.blocks.iter() {
        let Some(Some(entry)) = entries.get(block_id.raw() as usize) else {
            continue;
        };
        let mut state = entry.clone();
        let mut boundaries = Vec::with_capacity(block.statements.len().saturating_add(1));
        boundaries.push(state.clone());
        for (statement_index, statement) in block.statements.iter().enumerate() {
            transfer_statement_at(
                block_id,
                statement_index,
                statement,
                &mut state,
                alias,
                exposed,
            );
            boundaries.push(state.clone());
        }
        if let Some(slot) = out.get_mut(block_id.raw() as usize) {
            *slot = Some(boundaries);
        }
    }
    out
}

fn transfer_statement_at(
    block_id: BasicBlockId,
    statement_index: usize,
    statement: &Statement,
    state: &mut [ReachingOrigin],
    alias: &AliasFacts,
    exposed: &HashSet<LocalId>,
) {
    match statement {
        Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
            if !matches!(place, Place::Local(_)) {
                clobber_exposed(alias.place_clobber(place), alias, exposed, state);
            }
            if let Some(Place::Local(local)) = statement_def_place(statement) {
                define_local(
                    state,
                    *local,
                    DefLocation::Statement {
                        block: block_id,
                        statement: statement_index,
                    },
                );
            }
        }
        Statement::Store { address, .. } => {
            clobber_exposed(alias.address_clobber(address), alias, exposed, state);
        }
    }
}

fn define_local(state: &mut [ReachingOrigin], local: LocalId, location: DefLocation) {
    write_state(
        state,
        local,
        ReachingOrigin::Unique(DefSite { local, location }),
    );
}

fn write_state(state: &mut [ReachingOrigin], local: LocalId, origin: ReachingOrigin) {
    if let Some(slot) = state.get_mut(local.raw() as usize) {
        *slot = origin;
    }
}

fn clobber_exposed(
    clobber: MemoryClobber,
    alias: &AliasFacts,
    exposed: &HashSet<LocalId>,
    state: &mut [ReachingOrigin],
) {
    for local in exposed {
        if clobber.may_clobber_place(alias, &Place::Local(*local)) {
            write_state(
                state,
                *local,
                ReachingOrigin::Unknown(ReachingUnknown::IndirectClobber),
            );
        }
    }
}

fn join_states(lhs: &[ReachingOrigin], rhs: &[ReachingOrigin]) -> Vec<ReachingOrigin> {
    lhs.iter()
        .copied()
        .zip(rhs.iter().copied())
        .map(|(lhs, rhs)| join_origin(lhs, rhs))
        .collect()
}

fn join_origin(lhs: ReachingOrigin, rhs: ReachingOrigin) -> ReachingOrigin {
    if lhs == rhs {
        return lhs;
    }
    match (lhs, rhs) {
        (ReachingOrigin::Unknown(reason), _) | (_, ReachingOrigin::Unknown(reason)) => {
            ReachingOrigin::Unknown(reason)
        }
        (ReachingOrigin::Conflict, _) | (_, ReachingOrigin::Conflict) => ReachingOrigin::Conflict,
        _ => ReachingOrigin::Conflict,
    }
}

fn collect_value_uses(function: &MirFunction) -> Vec<Vec<ProgramPoint>> {
    let mut uses = vec![Vec::new(); function.locals.len()];
    for (block_id, block) in function.blocks.iter() {
        for (index, statement) in block.statements.iter().enumerate() {
            let point = ProgramPoint::before_statement(block_id, index);
            visit_statement_read_places(statement, &mut |place| {
                if let Place::Local(local) = place {
                    push_use(&mut uses, *local, point);
                }
            });
        }
        let point = ProgramPoint::before_terminator(block_id, block.statements.len());
        visit_terminator_read_places(&block.terminator, &mut |place| {
            if let Place::Local(local) = place {
                push_use(&mut uses, *local, point);
            }
        });
    }
    uses
}

fn push_use(uses: &mut [Vec<ProgramPoint>], local: LocalId, point: ProgramPoint) {
    if let Some(points) = uses.get_mut(local.raw() as usize) {
        if points.last().copied() != Some(point) {
            points.push(point);
        }
    }
}
