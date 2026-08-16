//! Fail-closed value and address stability proofs at MIR program points.

use std::collections::BTreeSet;

use crate::hir::ConstValue;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::memory_effects::RegionMemoryEffects;
use crate::mir::analysis::memory_ssa::{MemoryAccess, MemoryLocation, MemorySsaLite};
use crate::mir::analysis::reaching_definition::{
    ProgramPoint, ReachingDefinitionAnalysis, ReachingOrigin, ReachingUnknown,
};
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::visit::{
    function_contains_move, statement_def_place, statement_defines_local,
};
use crate::mir::{LocalId, MirFunction, Operand, Place, Terminator};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueSource {
    Constant(ConstValue),
    AddressSnapshot { at: ProgramPoint },
    LocalSnapshot { local: LocalId, at: ProgramPoint },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueStability {
    Stable(ValueSource),
    DirectlyModified,
    IndirectlyClobbered,
    Consumed,
    Unknown(ValueStabilityUnknown),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueStabilityUnknown {
    UnsupportedLocal,
    InvalidPoint,
    Unreachable,
    ContainsMove,
    IncompleteAnalysis,
    AddressNotStable,
    RegionNotAnalyzable,
    UnsupportedRegion,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddressSnapshot {
    at: ProgramPoint,
    dependencies: Vec<ValueSource>,
}

impl AddressSnapshot {
    pub fn dependency_snapshots(&self) -> &[ValueSource] {
        &self.dependencies
    }
}

#[derive(Debug, Clone)]
pub struct ValueStabilityAnalysis {
    cfg: Cfg,
    alias: AliasFacts,
    reaching: ReachingDefinitionAnalysis,
    memory: MemorySsaLite,
    contains_move: bool,
}

impl ValueStabilityAnalysis {
    pub fn new(
        function: &MirFunction,
        cfg: &Cfg,
        alias: &AliasFacts,
        reaching: &ReachingDefinitionAnalysis,
        memory: &MemorySsaLite,
    ) -> Self {
        Self {
            cfg: cfg.clone(),
            alias: alias.clone(),
            reaching: reaching.clone(),
            memory: memory.clone(),
            contains_move: function_contains_move(function),
        }
    }

    pub fn unchanged_between(
        &self,
        function: &MirFunction,
        local: LocalId,
        start: ProgramPoint,
        end: ProgramPoint,
    ) -> ValueStability {
        if start.block != end.block || start.statement_boundary > end.statement_boundary {
            return ValueStability::Unknown(ValueStabilityUnknown::InvalidPoint);
        }
        let Some(block) = function.blocks.get(start.block) else {
            return ValueStability::Unknown(ValueStabilityUnknown::InvalidPoint);
        };
        if end.statement_boundary > block.statements.len() {
            return ValueStability::Unknown(ValueStabilityUnknown::InvalidPoint);
        }
        if !self.block_reachable_from_entry(function.entry, start.block) {
            return ValueStability::Unknown(ValueStabilityUnknown::Unreachable);
        }

        if block.statements[start.statement_boundary..end.statement_boundary]
            .iter()
            .any(|statement| statement_defines_local(statement, local))
        {
            return ValueStability::DirectlyModified;
        }
        if self.contains_move {
            return ValueStability::Consumed;
        }
        if !self.reaching.is_complete() || !self.memory.is_complete() {
            return ValueStability::Unknown(ValueStabilityUnknown::IncompleteAnalysis);
        }
        let Some(effects) = RegionMemoryEffects::from_memory_ssa_statement_range_filtered(
            &self.memory,
            start.block,
            start.statement_boundary,
            end.statement_boundary,
            |access| !is_direct_local_statement_def(function, access),
        ) else {
            return ValueStability::Unknown(ValueStabilityUnknown::RegionNotAnalyzable);
        };
        if effects.may_clobber(&self.alias, &MemoryKey::Local(local.raw())) {
            return ValueStability::IndirectlyClobbered;
        }

        self.local_snapshot_at(function, local, start)
    }

    fn local_snapshot_at(
        &self,
        function: &MirFunction,
        local: LocalId,
        at: ProgramPoint,
    ) -> ValueStability {
        let origin = self.reaching.origin_at(function, local, at);
        match origin {
            ReachingOrigin::EntryParam(_)
            | ReachingOrigin::InitialZero(_)
            | ReachingOrigin::Unique(_)
            | ReachingOrigin::Conflict
            | ReachingOrigin::Unknown(ReachingUnknown::IndirectClobber) => {
                // This names the dynamic value at one reachable point; it
                // does not claim a unique definition. The enclosing query
                // separately proves that no direct or aliasing write changes
                // that snapshot over the requested interval or region.
                ValueStability::Stable(ValueSource::LocalSnapshot { local, at })
            }
            ReachingOrigin::Unknown(reason) => {
                ValueStability::Unknown(unknown_from_reaching(reason))
            }
        }
    }

    fn local_snapshot_source(
        &self,
        function: &MirFunction,
        local: LocalId,
        at: ProgramPoint,
    ) -> Option<ValueSource> {
        match self.local_snapshot_at(function, local, at) {
            ValueStability::Stable(source) => Some(source),
            ValueStability::DirectlyModified
            | ValueStability::IndirectlyClobbered
            | ValueStability::Consumed
            | ValueStability::Unknown(_) => None,
        }
    }

    pub fn is_loop_invariant(
        &self,
        function: &MirFunction,
        natural_loop: &NaturalLoop,
        operand: &Operand,
    ) -> ValueStability {
        self.operand_invariant_in_blocks(
            function,
            natural_loop.header,
            &natural_loop.blocks,
            operand,
        )
    }

    pub fn all_operands_are_loop_invariant<'a>(
        &self,
        function: &MirFunction,
        operands: impl IntoIterator<Item = (&'a NaturalLoop, &'a Operand)>,
    ) -> bool {
        operands.into_iter().all(|(natural_loop, operand)| {
            matches!(
                self.is_loop_invariant(function, natural_loop, operand),
                ValueStability::Stable(_)
            )
        })
    }

    pub fn operand_invariant_in_blocks(
        &self,
        function: &MirFunction,
        region_entry: crate::mir::BasicBlockId,
        region_blocks: &[crate::mir::BasicBlockId],
        operand: &Operand,
    ) -> ValueStability {
        if self.contains_move {
            return ValueStability::Consumed;
        }
        if !self.reaching.is_complete() || !self.memory.is_complete() {
            return ValueStability::Unknown(ValueStabilityUnknown::IncompleteAnalysis);
        }
        if region_blocks.is_empty() || !region_blocks.contains(&region_entry) {
            return ValueStability::Unknown(ValueStabilityUnknown::UnsupportedRegion);
        }
        if !self.block_reachable_from_entry(function.entry, region_entry) {
            return ValueStability::Unknown(ValueStabilityUnknown::Unreachable);
        }
        let local = match operand {
            Operand::Const(value) => return ValueStability::Stable(ValueSource::Constant(*value)),
            Operand::Copy(place) => {
                let Place::Local(local) = place.as_ref() else {
                    return ValueStability::Unknown(ValueStabilityUnknown::AddressNotStable);
                };
                *local
            }
            Operand::Move(_) => return ValueStability::Consumed,
        };
        match region_directly_defines_local(function, region_blocks, local) {
            Some(true) => return ValueStability::DirectlyModified,
            Some(false) => {}
            None => return ValueStability::Unknown(ValueStabilityUnknown::UnsupportedRegion),
        }
        let Some(effects) = RegionMemoryEffects::from_memory_ssa_filtered(
            &self.memory,
            region_blocks.iter().copied(),
            None,
            |access| !is_direct_local_statement_def(function, access),
        ) else {
            return ValueStability::Unknown(ValueStabilityUnknown::RegionNotAnalyzable);
        };
        if effects.may_clobber(&self.alias, &MemoryKey::Local(local.raw())) {
            return ValueStability::IndirectlyClobbered;
        }
        self.local_snapshot_at(function, local, ProgramPoint::block_entry(region_entry))
    }

    pub fn try_address_snapshot(
        &self,
        function: &MirFunction,
        address: &Operand,
        at: ProgramPoint,
    ) -> Option<AddressSnapshot> {
        if self.contains_move {
            return None;
        }
        let Some(block) = function.blocks.get(at.block) else {
            return None;
        };
        if at.statement_boundary > block.statements.len() {
            return None;
        }
        if !self.block_reachable_from_entry(function.entry, at.block) {
            return None;
        }
        let dependency_locals = self.address_dependencies(address)?;
        let dependencies = dependency_locals
            .into_iter()
            .map(|local| self.local_snapshot_source(function, local, at))
            .collect::<Option<Vec<_>>>()?;
        Some(AddressSnapshot { at, dependencies })
    }

    pub fn address_unchanged_between(
        &self,
        function: &MirFunction,
        snapshot: &AddressSnapshot,
        end: ProgramPoint,
    ) -> ValueStability {
        for dependency in &snapshot.dependencies {
            let ValueSource::LocalSnapshot { local, at, .. } = dependency else {
                continue;
            };
            match self.unchanged_between(function, *local, *at, end) {
                ValueStability::Stable(_) => {}
                other => return other,
            }
        }
        ValueStability::Stable(address_snapshot_source(snapshot))
    }

    fn address_dependencies(&self, address: &Operand) -> Option<Vec<LocalId>> {
        let dependency_locals = match address {
            Operand::Copy(place) if self.alias.precise_address_key(address).is_some() => {
                let Place::Local(local) = place.as_ref() else {
                    return None;
                };
                vec![*local]
            }
            Operand::Copy(place) => address_dependencies_for_place(place)?,
            Operand::Const(_) | Operand::Move(_) => return None,
        };
        self.alias.precise_address_key(address).or_else(|| {
            let Operand::Copy(place) = address else {
                return None;
            };
            self.alias.exact_place_key(place)
        })?;
        Some(dependency_locals)
    }

    fn block_reachable_from_entry(
        &self,
        entry: crate::mir::BasicBlockId,
        target: crate::mir::BasicBlockId,
    ) -> bool {
        if entry == target {
            return true;
        }
        let mut seen = BTreeSet::new();
        let mut stack = vec![entry];
        while let Some(block) = stack.pop() {
            if !seen.insert(block) {
                continue;
            }
            for successor in self.cfg.successors(block) {
                if *successor == target {
                    return true;
                }
                stack.push(*successor);
            }
        }
        false
    }
}

fn region_directly_defines_local(
    function: &MirFunction,
    region_blocks: &[crate::mir::BasicBlockId],
    local: LocalId,
) -> Option<bool> {
    for block_id in region_blocks {
        let block = function.blocks.get(*block_id)?;
        if block
            .statements
            .iter()
            .any(|statement| statement_defines_local(statement, local))
            || terminator_directly_defines_local(&block.terminator, local)
        {
            return Some(true);
        }
    }
    Some(false)
}

fn terminator_directly_defines_local(terminator: &Terminator, local: LocalId) -> bool {
    matches!(
        terminator,
        Terminator::Call {
            destination: Some(Place::Local(defined)),
            ..
        } if *defined == local
    )
}

fn is_direct_local_statement_def(function: &MirFunction, access: &MemoryAccess) -> bool {
    let MemoryLocation::Statement { block, index } = access.location else {
        return false;
    };
    let Some(block) = function
        .blocks
        .get(crate::mir::BasicBlockId::from_raw(block))
    else {
        return false;
    };
    block
        .statements
        .get(index)
        .and_then(statement_def_place)
        .is_some_and(|place| matches!(place, Place::Local(_)))
}

fn address_snapshot_source(snapshot: &AddressSnapshot) -> ValueSource {
    ValueSource::AddressSnapshot { at: snapshot.at }
}

fn address_dependencies_for_place(place: &Place) -> Option<Vec<LocalId>> {
    let mut locals = BTreeSet::new();
    collect_place_address_dependencies(place, &mut locals)?;
    Some(locals.into_iter().collect())
}

fn collect_place_address_dependencies(place: &Place, locals: &mut BTreeSet<LocalId>) -> Option<()> {
    match place {
        Place::Local(_) | Place::Global(_) => Some(()),
        Place::Deref(local) => {
            locals.insert(*local);
            Some(())
        }
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            collect_place_address_dependencies(base, locals)?;
            collect_index_address_dependencies(index, locals)
        }
    }
}

fn collect_index_address_dependencies(
    operand: &Operand,
    locals: &mut BTreeSet<LocalId>,
) -> Option<()> {
    match operand {
        Operand::Const(_) => Some(()),
        Operand::Copy(place) => {
            let Place::Local(local) = place.as_ref() else {
                return None;
            };
            locals.insert(*local);
            Some(())
        }
        Operand::Move(_) => None,
    }
}

fn unknown_from_reaching(reason: ReachingUnknown) -> ValueStabilityUnknown {
    match reason {
        ReachingUnknown::UnsupportedLocal => ValueStabilityUnknown::UnsupportedLocal,
        ReachingUnknown::IndirectClobber => ValueStabilityUnknown::RegionNotAnalyzable,
        ReachingUnknown::Unreachable => ValueStabilityUnknown::Unreachable,
        ReachingUnknown::InvalidPoint => ValueStabilityUnknown::InvalidPoint,
        ReachingUnknown::ContainsMove => ValueStabilityUnknown::ContainsMove,
        ReachingUnknown::AnalysisBudget => ValueStabilityUnknown::IncompleteAnalysis,
    }
}
