//! Forward data-flow facts for the static definition reaching a MIR program point.
//!
//! A `Unique` result identifies one static definition on every path to one
//! point. It does not prove that two points observe the same dynamic value:
//! the same statement can execute again through a loop backedge. Consumers
//! that need cross-point value equality must additionally prove that the
//! definition cannot be re-executed or clobbered between those points.

use std::collections::{HashSet, VecDeque};

use crate::hir::ConstValue;
use crate::mir::analysis::Cfg;
use crate::mir::analysis::alias::{AliasFacts, MemoryClobber};
use crate::mir::core::expr::address_taken_plain_locals;
use crate::mir::core::expr::operand_local;
use crate::mir::core::visit::{
    function_contains_move, statement_def_place, visit_statement_read_places,
    visit_terminator_read_places,
};
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, MirType, Operand, Place, Rvalue, Statement, Terminator,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DefSite {
    pub local: LocalId,
    pub location: DefLocation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DefLocation {
    Statement {
        block: BasicBlockId,
        statement: usize,
    },
    /// A call destination becomes defined on the call's outgoing edge. Call
    /// arguments therefore still observe the origin before this definition.
    Call { block: BasicBlockId },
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

/// Whether a definition can execute on a path from a region entry to one
/// program point without re-entering that region. This is distinct from
/// [`ReachingOrigin`]: a loop header can merge different cross-iteration
/// origins while still having no definition earlier in the current iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionDefinitionFact {
    NoDefinition,
    MayDefinition,
    Unknown(ReachingUnknown),
}

/// Proof that an operand has one i32 constant value at one exact program
/// point. `Unknown` never authorizes a rewrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum I32ConstantFact {
    Constant(i32),
    Unknown,
}

impl I32ConstantFact {
    pub const fn value(self) -> Option<i32> {
        match self {
            Self::Constant(value) => Some(value),
            Self::Unknown => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReachingDefinitionAnalysis {
    block_boundaries: Vec<Option<Vec<Vec<ReachingOrigin>>>>,
    complete: bool,
    incomplete_reason: Option<ReachingUnknown>,
    value_uses: Vec<Vec<ProgramPoint>>,
    cfg: Cfg,
    alias: AliasFacts,
    exposed: HashSet<LocalId>,
}

impl ReachingDefinitionAnalysis {
    pub fn new(function: &MirFunction, cfg: &Cfg, alias: &AliasFacts) -> Self {
        let value_uses = collect_value_uses(function);
        let exposed = address_taken_plain_locals(function);
        if function_contains_move(function) {
            return Self {
                block_boundaries: vec![None; function.blocks.len()],
                complete: false,
                incomplete_reason: Some(ReachingUnknown::ContainsMove),
                value_uses,
                cfg: cfg.clone(),
                alias: alias.clone(),
                exposed,
            };
        }

        let seed = initial_state(function);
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
            cfg: cfg.clone(),
            alias: alias.clone(),
            exposed,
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

    /// Resolves an i32 constant through a chain of uniquely reaching scalar
    /// copies at exact program points. The query rejects moves, joins, calls,
    /// indirect clobbers, unsupported rvalues, and static definition cycles.
    pub fn i32_constant_at(
        &self,
        function: &MirFunction,
        operand: &Operand,
        mut point: ProgramPoint,
    ) -> I32ConstantFact {
        if !self.complete {
            return I32ConstantFact::Unknown;
        }
        let Some(block) = function.blocks.get(point.block) else {
            return I32ConstantFact::Unknown;
        };
        if point.statement_boundary > block.statements.len() {
            return I32ConstantFact::Unknown;
        }
        let mut operand = operand;
        let mut visited = HashSet::new();
        loop {
            match operand {
                Operand::Const(ConstValue::I32(value)) => {
                    return I32ConstantFact::Constant(*value);
                }
                Operand::Copy(_) => {}
                Operand::Const(
                    ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
                )
                | Operand::Move(_) => {
                    return I32ConstantFact::Unknown;
                }
            }
            let Some(local) = operand_local(operand) else {
                return I32ConstantFact::Unknown;
            };
            if !function.locals.get(local).is_some_and(|declaration| {
                declaration.object.is_none() && declaration.ty == MirType::I32
            }) {
                return I32ConstantFact::Unknown;
            }
            let definition = match self.origin_at(function, local, point) {
                ReachingOrigin::InitialZero(initial) if initial == local => {
                    return I32ConstantFact::Constant(0);
                }
                ReachingOrigin::Unique(definition) => definition,
                ReachingOrigin::EntryParam(_)
                | ReachingOrigin::InitialZero(_)
                | ReachingOrigin::Conflict
                | ReachingOrigin::Unknown(_) => return I32ConstantFact::Unknown,
            };
            if !visited.insert(definition) {
                return I32ConstantFact::Unknown;
            }
            let DefLocation::Statement { block, statement } = definition.location else {
                return I32ConstantFact::Unknown;
            };
            let Some(Rvalue::Use(value)) = self.definition_rvalue(function, definition) else {
                return I32ConstantFact::Unknown;
            };
            operand = value;
            point = ProgramPoint::before_statement(block, statement);
        }
    }

    pub fn i32_constant_before_terminator(
        &self,
        function: &MirFunction,
        block: BasicBlockId,
        operand: &Operand,
    ) -> I32ConstantFact {
        let Some(block_data) = function.blocks.get(block) else {
            return I32ConstantFact::Unknown;
        };
        self.i32_constant_at(
            function,
            operand,
            ProgramPoint::before_terminator(block, block_data.statements.len()),
        )
    }

    /// Proves whether `local` may be defined before `point` on any path that
    /// starts at `region_entry` and stays within `region_blocks`. Edges back to
    /// `region_entry` are excluded, so the fact describes one region
    /// invocation (for a natural loop, one iteration) rather than conflating
    /// definitions from prior iterations.
    pub fn definition_before_in_region_invocation(
        &self,
        function: &MirFunction,
        region_entry: BasicBlockId,
        region_blocks: &[BasicBlockId],
        local: LocalId,
        point: ProgramPoint,
    ) -> RegionDefinitionFact {
        if !self.complete {
            let reason = match self.incomplete_reason {
                Some(reason) => reason,
                None => ReachingUnknown::AnalysisBudget,
            };
            return RegionDefinitionFact::Unknown(reason);
        }
        if !supported_local(function, local) {
            return RegionDefinitionFact::Unknown(ReachingUnknown::UnsupportedLocal);
        }
        let Some(point_block) = function.blocks.get(point.block) else {
            return RegionDefinitionFact::Unknown(ReachingUnknown::InvalidPoint);
        };
        if point.statement_boundary > point_block.statements.len() {
            return RegionDefinitionFact::Unknown(ReachingUnknown::InvalidPoint);
        }
        let region = region_blocks.iter().copied().collect::<HashSet<_>>();
        if !region.contains(&region_entry) || !region.contains(&point.block) {
            return RegionDefinitionFact::Unknown(ReachingUnknown::InvalidPoint);
        }
        if region
            .iter()
            .any(|block| function.blocks.get(*block).is_none())
        {
            return RegionDefinitionFact::Unknown(ReachingUnknown::InvalidPoint);
        }

        let mut entries = vec![None; function.blocks.len()];
        if let Some(entry) = entries.get_mut(region_entry.raw() as usize) {
            *entry = Some(false);
        }
        let mut worklist = VecDeque::from([region_entry]);
        while let Some(block_id) = worklist.pop_front() {
            let Some(Some(mut may_define)) = entries.get(block_id.raw() as usize).copied() else {
                continue;
            };
            let Some(block) = function.blocks.get(block_id) else {
                return RegionDefinitionFact::Unknown(ReachingUnknown::InvalidPoint);
            };
            for statement in &block.statements {
                may_define |= self.statement_may_define_local(statement, local);
            }
            may_define |= self.terminator_may_define_local(&block.terminator, local);
            for successor in self.cfg.successors(block_id) {
                if *successor == region_entry || !region.contains(successor) {
                    continue;
                }
                let Some(slot) = entries.get_mut(successor.raw() as usize) else {
                    return RegionDefinitionFact::Unknown(ReachingUnknown::InvalidPoint);
                };
                let previous = match *slot {
                    Some(previous) => previous,
                    None => false,
                };
                let next = Some(previous || may_define);
                if *slot != next {
                    *slot = next;
                    worklist.push_back(*successor);
                }
            }
        }

        let Some(Some(mut may_define)) = entries.get(point.block.raw() as usize).copied() else {
            return RegionDefinitionFact::Unknown(ReachingUnknown::Unreachable);
        };
        for statement in point_block.statements.iter().take(point.statement_boundary) {
            may_define |= self.statement_may_define_local(statement, local);
        }
        if may_define {
            RegionDefinitionFact::MayDefinition
        } else {
            RegionDefinitionFact::NoDefinition
        }
    }

    fn statement_may_define_local(&self, statement: &Statement, local: LocalId) -> bool {
        match statement {
            Statement::Assign { place, .. }
            | Statement::StorePointer { place, .. }
            | Statement::ZeroInit { place, .. } => {
                matches!(place, Place::Local(defined) if *defined == local)
                    || (!matches!(place, Place::Local(_))
                        && self.exposed.contains(&local)
                        && self
                            .alias
                            .place_clobber(place)
                            .may_clobber_place(&self.alias, &Place::Local(local)))
            }
            Statement::Store { address, .. } => {
                self.exposed.contains(&local)
                    && self
                        .alias
                        .address_clobber(address)
                        .may_clobber_place(&self.alias, &Place::Local(local))
            }
        }
    }

    fn terminator_may_define_local(&self, terminator: &Terminator, local: LocalId) -> bool {
        let Terminator::Call { destination, .. } = terminator else {
            return false;
        };
        self.exposed.contains(&local)
            || matches!(destination, Some(Place::Local(defined)) if *defined == local)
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
        Statement::Assign { place, .. }
        | Statement::StorePointer { place, .. }
        | Statement::ZeroInit { place, .. } => {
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
