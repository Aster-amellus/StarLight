use crate::mir::analysis::alias::{AliasFacts, MemoryClobber, MemoryKey};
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
    pub fn analyze(
        function: &MirFunction,
        alias: &AliasFacts,
        blocks: impl IntoIterator<Item = BasicBlockId>,
    ) -> Option<Self> {
        let mut effects = Self::default();
        for block in blocks {
            let block = function.blocks.get(block)?;
            for statement in &block.statements {
                match statement {
                    Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
                        effects.record(alias.place_clobber(place));
                    }
                    Statement::Store { address, .. } => {
                        effects.record(alias.address_clobber(address));
                    }
                }
            }
            if let Terminator::Call { destination, .. } = &block.terminator {
                effects.record(MemoryClobber::Unknown);
                if let Some(destination) = destination {
                    effects.record(alias.place_clobber(destination));
                }
            }
        }
        Some(effects)
    }

    pub fn is_read_only(&self) -> bool {
        self.clobbers.is_empty()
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
}
