use crate::mir::analysis::alias::{AliasFacts, MemoryClobber, MemoryKey};
use crate::mir::analysis::memory_ssa::{
    MemoryAccess, MemoryAccessKind, MemoryLocation, MemorySsaLite,
};
use crate::mir::{BasicBlockId, MirFunction, Place, Statement, Terminator};

/// Conservative write summary for a selected MIR block region.
///
/// The summary deliberately records only effects that matter to motion
/// legality. Reads do not constrain `may_clobber`, while calls contribute an
/// unknown barrier and their explicit destination write.
#[derive(Debug, Clone, Default)]
pub struct RegionMemoryEffects {
    clobbers: Vec<MemoryClobber>,
}

impl RegionMemoryEffects {
    /// Builds a write summary from complete MemorySSA events.
    ///
    /// This is the preferred path for passes that already require MemorySSA:
    /// it preserves source order without rescanning MIR statements and fails
    /// closed when the bounded analysis is incomplete. `excluded_def` is only
    /// for a transform that separately validates one complete candidate write
    /// and needs to query all competing clobbers.
    pub fn from_memory_ssa(
        memory: &MemorySsaLite,
        blocks: impl IntoIterator<Item = BasicBlockId>,
        excluded_def: Option<MemoryLocation>,
    ) -> Option<Self> {
        Self::from_memory_ssa_filtered(memory, blocks, excluded_def, |_| true)
    }

    pub(crate) fn from_memory_ssa_filtered(
        memory: &MemorySsaLite,
        blocks: impl IntoIterator<Item = BasicBlockId>,
        excluded_def: Option<MemoryLocation>,
        mut include_def: impl FnMut(&MemoryAccess) -> bool,
    ) -> Option<Self> {
        let mut effects = Self::default();
        for block in blocks {
            for access in memory.accesses_in_block(block)? {
                if excluded_def != Some(access.location) && include_def(access) {
                    if let MemoryAccessKind::Def { clobber } = &access.kind {
                        effects.record(clobber.clone());
                    }
                }
            }
        }
        Some(effects)
    }

    pub(crate) fn from_memory_ssa_statement_range_filtered(
        memory: &MemorySsaLite,
        block: BasicBlockId,
        start: usize,
        end: usize,
        mut include_def: impl FnMut(&MemoryAccess) -> bool,
    ) -> Option<Self> {
        if start > end {
            return None;
        }
        let mut effects = Self::default();
        for access in memory.accesses_in_block(block)? {
            let MemoryLocation::Statement {
                block: access_block,
                index,
            } = access.location
            else {
                continue;
            };
            if access_block == block.raw() && start <= index && index < end && include_def(access) {
                if let MemoryAccessKind::Def { clobber } = &access.kind {
                    effects.record(clobber.clone());
                }
            }
        }
        Some(effects)
    }

    pub fn analyze(
        function: &MirFunction,
        alias: &AliasFacts,
        blocks: impl IntoIterator<Item = BasicBlockId>,
    ) -> Option<Self> {
        let mut effects = Self::default();
        for block in blocks {
            let block = function.blocks.get(block)?;
            effects.record_statements(alias, block);
            if let Terminator::Call { destination, .. } = &block.terminator {
                effects.record(MemoryClobber::Unknown);
                if let Some(destination) = destination {
                    effects.record(alias.place_clobber(destination));
                }
            }
        }
        Some(effects)
    }

    /// Summarizes statement writes only. This boundary is for clients that
    /// separately prove call effects, such as pure-call loop transforms.
    pub(crate) fn from_statements(
        function: &MirFunction,
        alias: &AliasFacts,
        blocks: impl IntoIterator<Item = BasicBlockId>,
    ) -> Option<Self> {
        let mut effects = Self::default();
        for block in blocks {
            let block = function.blocks.get(block)?;
            effects.record_statements(alias, block);
        }
        Some(effects)
    }

    pub fn may_clobber(&self, alias: &AliasFacts, key: &MemoryKey) -> bool {
        self.clobbers
            .iter()
            .any(|clobber| clobber.may_clobber(alias, key))
    }

    pub fn may_clobber_place(&self, alias: &AliasFacts, place: &Place) -> bool {
        self.clobbers
            .iter()
            .any(|clobber| clobber.may_clobber_place(alias, place))
    }

    pub fn clobbers(&self) -> &[MemoryClobber] {
        &self.clobbers
    }

    fn record(&mut self, clobber: MemoryClobber) {
        if !self.clobbers.contains(&clobber) {
            self.clobbers.push(clobber);
        }
    }

    fn record_statements(&mut self, alias: &AliasFacts, block: &crate::mir::BasicBlock) {
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, .. }
                | Statement::StorePointer { place, .. }
                | Statement::ZeroInit { place, .. } => {
                    self.record(alias.place_clobber(place));
                }
                Statement::Store { address, .. } => {
                    self.record(alias.address_clobber(address));
                }
            }
        }
    }
}
