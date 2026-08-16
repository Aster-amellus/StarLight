use std::collections::{BTreeMap, BTreeSet};

use crate::hir::ConstValue;
use crate::mir::analysis::alias::{AliasFacts, MemoryBase, MemoryClobber, MemoryKey};
use crate::mir::core::cfg::unique_terminator_successors;
use crate::mir::core::visit::{visit_statement_read_places, visit_terminator_read_places};
use crate::mir::{
    BasicBlock, BasicBlockId, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemoryAccessId(u32);

impl MemoryAccessId {
    pub fn raw(self) -> u32 {
        self.0
    }
}

/// Stable identity for one memory-version merge at a CFG block entry.
///
/// Consumers compare this identity through proof queries. The analysis keeps a
/// flat incoming-definition list only for conservative fact meets; it does not
/// expose mutable solver state or a MemoryPhi object graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemoryPhiId(u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryLocation {
    Statement { block: u32, index: usize },
    Terminator { block: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReachingMemoryDef {
    Entry,
    Access(MemoryAccessId),
    /// Stable block-entry merge of distinct reaching definitions.
    Phi(MemoryPhiId),
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MemoryStamp {
    /// Reaching write whose target is not confined to one precise object.
    pub unknown: ReachingMemoryDef,
    /// Reaching write to any object. Only imprecise-base uses need this
    /// channel; precise uses are instead guarded by `unknown` plus `base`.
    pub all: Option<ReachingMemoryDef>,
    pub base: Option<ReachingMemoryDef>,
    pub key: Option<ReachingMemoryDef>,
}

/// Exact object version observed or established at one MIR program point.
///
/// Equality is meaningful because `definition` comes from the exact-key
/// MemorySSA channel. `Unknown` is not an identity and is never exported by
/// the exact-access queries.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExactMemoryVersion {
    key: MemoryKey,
    definition: ReachingMemoryDef,
}

impl ExactMemoryVersion {
    pub fn key(&self) -> &MemoryKey {
        &self.key
    }
}

/// Complete MemorySSA identity for one exact read.
///
/// The exact-key version supports store-to-load forwarding. The full stamp is
/// additionally required when comparing two reads because may-alias writes
/// advance the base or unknown channel without changing the exact-key channel.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExactMemoryUse {
    version: ExactMemoryVersion,
    stamp: MemoryStamp,
}

impl ExactMemoryUse {
    pub fn version(&self) -> &ExactMemoryVersion {
        &self.version
    }

    pub fn key(&self) -> &MemoryKey {
        self.version.key()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryAccessKind {
    Use {
        key: Option<MemoryKey>,
        stamp: MemoryStamp,
    },
    Def {
        clobber: MemoryClobber,
    },
}

impl MemoryAccessKind {
    pub fn key(&self) -> Option<&MemoryKey> {
        match self {
            Self::Use { key, .. } => key.as_ref(),
            Self::Def { clobber } => clobber.exact_key(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoredValueFact {
    Proven(ConstValue),
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryAccess {
    pub id: MemoryAccessId,
    pub location: MemoryLocation,
    pub kind: MemoryAccessKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryState {
    all: ReachingMemoryDef,
    unknown: ReachingMemoryDef,
    bases: BTreeMap<MemoryBase, ReachingMemoryDef>,
    keys: BTreeMap<MemoryKey, ReachingMemoryDef>,
}

impl MemoryState {
    pub fn entry() -> Self {
        Self {
            all: ReachingMemoryDef::Entry,
            unknown: ReachingMemoryDef::Entry,
            bases: BTreeMap::new(),
            keys: BTreeMap::new(),
        }
    }

    pub fn all(&self) -> ReachingMemoryDef {
        self.all
    }

    pub fn unknown(&self) -> ReachingMemoryDef {
        self.unknown
    }

    pub fn key(&self, key: &MemoryKey) -> ReachingMemoryDef {
        self.keys
            .get(key)
            .copied()
            .unwrap_or(ReachingMemoryDef::Entry)
    }

    pub fn base(&self, base: MemoryBase) -> ReachingMemoryDef {
        self.bases
            .get(&base)
            .copied()
            .unwrap_or(ReachingMemoryDef::Entry)
    }

    fn set_base(&mut self, base: MemoryBase, def: ReachingMemoryDef) {
        if def == ReachingMemoryDef::Entry {
            self.bases.remove(&base);
        } else {
            self.bases.insert(base, def);
        }
    }

    fn set_key(&mut self, key: MemoryKey, def: ReachingMemoryDef) {
        if def == ReachingMemoryDef::Entry {
            self.keys.remove(&key);
        } else {
            self.keys.insert(key, def);
        }
    }
}

#[derive(Debug, Clone)]
pub struct MemorySsaLite {
    complete: bool,
    accesses: Vec<MemoryAccess>,
    by_location: BTreeMap<MemoryLocation, Vec<MemoryAccessId>>,
    events_by_block: Vec<Vec<MemoryAccessId>>,
    in_states: Vec<Option<MemoryState>>,
    stored_values: Vec<StoredValueFact>,
    phi_incomings: BTreeMap<MemoryPhiId, Vec<ReachingMemoryDef>>,
}

// PERF: The solver can retain O(B*A) reaching-definition cells. Preserve that
// admission model for both input and output states, and bound the additional
// O(rounds*edges*channels) merge work separately below.
const MAX_MEMORY_STATE_CELLS: usize = 2_000_000;
const MAX_MEMORY_MERGE_OPERAND_VISITS: usize = 4_000_000;
const MAX_MEMORY_SOLVER_STEPS: usize = 1_000_000;

impl MemorySsaLite {
    pub fn new(function: &MirFunction, alias: &AliasFacts) -> Self {
        let mut builder = MemoryEventBuilder::new(function, alias);
        builder.collect_function(function);
        let state_cells = builder
            .accesses
            .len()
            .checked_add(1)
            .and_then(|channels| function.blocks.len().checked_mul(channels))
            // One access can introduce both an exact-key and a base channel;
            // retain input and output states for each CFG block.
            .and_then(|cells| cells.checked_mul(4));
        if state_cells.is_none_or(|cells| cells > MAX_MEMORY_STATE_CELLS) {
            return Self::empty(function.blocks.len());
        }

        let Some(solved) =
            solve_memory_states(function, &builder.events_by_block, &builder.accesses)
        else {
            return Self::empty(function.blocks.len());
        };
        let mut this = Self {
            complete: true,
            accesses: builder.accesses,
            by_location: builder.by_location,
            events_by_block: builder.events_by_block,
            in_states: solved.in_states,
            stored_values: builder.stored_values,
            phi_incomings: solved.phi_incomings,
        };
        this.fill_use_stamps(function);
        this
    }

    fn empty(block_count: usize) -> Self {
        Self {
            complete: false,
            accesses: Vec::new(),
            by_location: BTreeMap::new(),
            events_by_block: vec![Vec::new(); block_count],
            in_states: vec![None; block_count],
            stored_values: Vec::new(),
            phi_incomings: BTreeMap::new(),
        }
    }

    pub fn accesses(&self) -> &[MemoryAccess] {
        &self.accesses
    }

    /// Returns the memory events for `block` in MIR execution order.
    ///
    /// Absence is deliberately ambiguous between an invalid block and an
    /// incomplete bounded analysis: either case is insufficient to prove that
    /// a region contains no clobbers.
    pub fn accesses_in_block(&self, block: BasicBlockId) -> Option<&[MemoryAccess]> {
        if !self.complete {
            return None;
        }
        let ids = self.events_by_block.get(block.raw() as usize)?;
        let Some(first) = ids.first() else {
            return Some(&[]);
        };
        // The builder visits one block at a time and assigns dense IDs, so a
        // block's first ID and event count identify one contiguous slice.
        let start = first.raw() as usize;
        self.accesses.get(start..start.checked_add(ids.len())?)
    }

    /// Reports whether the analysis contains every memory event in the function.
    ///
    /// The bounded builder deliberately returns an incomplete empty result for
    /// oversized functions. Transformations that use absence of clobbers as a
    /// legality proof must reject that result instead of treating it as proof.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    pub fn access(&self, id: MemoryAccessId) -> Option<&MemoryAccess> {
        self.accesses.get(id.raw() as usize)
    }

    pub fn accesses_at(&self, location: MemoryLocation) -> impl Iterator<Item = &MemoryAccess> {
        self.by_location
            .get(&location)
            .into_iter()
            .flat_map(|ids| ids.iter())
            .filter_map(|id| self.access(*id))
    }

    pub fn in_state(&self, block: BasicBlockId) -> Option<&MemoryState> {
        self.in_states
            .get(block.raw() as usize)
            .and_then(Option::as_ref)
    }

    /// Returns the memory state immediately before all events at `location`.
    ///
    /// A MIR statement evaluates every read before applying its destination
    /// write, so all reads attached to one statement share this state.
    pub(crate) fn state_before_location(&self, location: MemoryLocation) -> Option<MemoryState> {
        if !self.complete {
            return None;
        }
        let block = match location {
            MemoryLocation::Statement { block, .. } | MemoryLocation::Terminator { block } => block,
        };
        let mut state = self.in_states.get(block as usize)?.clone()?;
        for id in self.events_by_block.get(block as usize)? {
            let access = self.access(*id)?;
            if access.location == location {
                return Some(state);
            }
            transfer_access(&mut state, *id, &access.kind);
        }
        None
    }

    /// Returns the exact-key, base, and alias-barrier channels for a use.
    ///
    /// A precise object's stamp contains its exact key, base epoch, and the
    /// epoch of writes with unknown provenance. An imprecise object instead
    /// contains the all-writes epoch, so a precise write can never disappear
    /// from a potentially aliasing load's version.
    pub fn use_stamp_at(
        &self,
        location: MemoryLocation,
        expected_key: &MemoryKey,
    ) -> Option<&MemoryStamp> {
        self.accesses_at(location).find_map(|access| {
            let MemoryAccessKind::Use {
                key: Some(key),
                stamp,
            } = &access.kind
            else {
                return None;
            };
            (key == expected_key).then_some(stamp)
        })
    }

    pub fn key_use_def_at(
        &self,
        location: MemoryLocation,
        expected_key: &MemoryKey,
    ) -> Option<ReachingMemoryDef> {
        self.use_stamp_at(location, expected_key)
            .and_then(|stamp| stamp.key)
    }

    pub fn key_def_at(
        &self,
        location: MemoryLocation,
        expected_key: &MemoryKey,
    ) -> Option<ReachingMemoryDef> {
        self.accesses_at(location).find_map(|access| {
            let MemoryAccessKind::Def { clobber } = &access.kind else {
                return None;
            };
            let key = clobber.exact_key()?;
            (key == expected_key).then_some(ReachingMemoryDef::Access(access.id))
        })
    }

    /// Returns the shared exact access identity for a read of `place`.
    ///
    /// Dynamic places are admitted only when AliasFacts proves their address
    /// expression changes solely through explicit scalar definitions. This is
    /// the common legality boundary used by load forwarding and load CSE.
    pub fn exact_use_at(
        &self,
        alias: &AliasFacts,
        place: &Place,
        location: MemoryLocation,
    ) -> Option<ExactMemoryUse> {
        let key = stable_exact_place_key(alias, place)?;
        let stamp = self.use_stamp_at(location, &key)?.clone();
        let definition = stamp.key?;
        if definition == ReachingMemoryDef::Unknown
            || stamp.unknown == ReachingMemoryDef::Unknown
            || stamp.base == Some(ReachingMemoryDef::Unknown)
            || stamp.all == Some(ReachingMemoryDef::Unknown)
        {
            return None;
        }
        Some(ExactMemoryUse {
            version: ExactMemoryVersion { key, definition },
            stamp,
        })
    }

    /// Returns the exact version established by a write to `place`.
    pub fn exact_def_at(
        &self,
        alias: &AliasFacts,
        place: &Place,
        location: MemoryLocation,
    ) -> Option<ExactMemoryVersion> {
        let key = stable_exact_place_key(alias, place)?;
        let definition = self.key_def_at(location, &key)?;
        Some(ExactMemoryVersion { key, definition })
    }

    /// Returns the scalar constant held by an exact global immediately before
    /// `location`, when every reaching memory definition proves the same value.
    pub fn stored_value_before(
        &self,
        alias: &AliasFacts,
        place: &Place,
        location: MemoryLocation,
    ) -> StoredValueFact {
        if !self.complete {
            return StoredValueFact::Unknown;
        }
        let Some(key @ MemoryKey::Global(_)) = alias.precise_place_key(place) else {
            return StoredValueFact::Unknown;
        };
        let Some(state) = self.state_before_location(location) else {
            return StoredValueFact::Unknown;
        };
        self.stored_value_for_stamp(&key, &stamp_for_key(&state, Some(&key)))
    }

    pub fn stored_value_at_use(&self, exact_use: &ExactMemoryUse) -> StoredValueFact {
        let expected_key = exact_use.key();
        if !self.complete || !matches!(expected_key, MemoryKey::Global(_)) {
            return StoredValueFact::Unknown;
        }
        self.stored_value_for_stamp(expected_key, &exact_use.stamp)
    }

    fn stored_value_for_stamp(
        &self,
        expected_key: &MemoryKey,
        stamp: &MemoryStamp,
    ) -> StoredValueFact {
        if stamp.unknown != ReachingMemoryDef::Entry {
            return StoredValueFact::Unknown;
        }
        let (Some(key_definition), Some(base_definition)) = (stamp.key, stamp.base) else {
            return StoredValueFact::Unknown;
        };
        meet_stored_values([
            self.stored_value_for_definition(expected_key, key_definition, &mut BTreeSet::new()),
            self.stored_value_for_definition(expected_key, base_definition, &mut BTreeSet::new()),
        ])
    }

    fn stored_value_for_definition(
        &self,
        expected_key: &MemoryKey,
        definition: ReachingMemoryDef,
        active_phis: &mut BTreeSet<MemoryPhiId>,
    ) -> StoredValueFact {
        match definition {
            ReachingMemoryDef::Access(id) => self.stored_value_for_access(expected_key, id),
            ReachingMemoryDef::Phi(id) => self.stored_value_for_phi(expected_key, id, active_phis),
            ReachingMemoryDef::Entry | ReachingMemoryDef::Unknown => StoredValueFact::Unknown,
        }
    }

    fn stored_value_for_access(
        &self,
        expected_key: &MemoryKey,
        id: MemoryAccessId,
    ) -> StoredValueFact {
        let Some(access) = self.access(id) else {
            return StoredValueFact::Unknown;
        };
        let MemoryAccessKind::Def { clobber } = &access.kind else {
            return StoredValueFact::Unknown;
        };
        if clobber.clobbers_unknown() || clobber.exact_key() != Some(expected_key) {
            return StoredValueFact::Unknown;
        }
        self.stored_values
            .get(id.raw() as usize)
            .cloned()
            .unwrap_or(StoredValueFact::Unknown)
    }

    fn stored_value_for_phi(
        &self,
        expected_key: &MemoryKey,
        id: MemoryPhiId,
        active_phis: &mut BTreeSet<MemoryPhiId>,
    ) -> StoredValueFact {
        if !active_phis.insert(id) {
            return StoredValueFact::Unknown;
        }
        let result = self
            .phi_incomings
            .get(&id)
            .map(|incomings| {
                meet_stored_values(incomings.iter().map(|definition| {
                    self.stored_value_for_definition(expected_key, *definition, active_phis)
                }))
            })
            .unwrap_or(StoredValueFact::Unknown);
        active_phis.remove(&id);
        result
    }

    fn fill_use_stamps(&mut self, function: &MirFunction) {
        for (block_id, _) in function.blocks.iter() {
            let block_index = block_id.raw() as usize;
            let Some(event_ids) = self.events_by_block.get(block_index) else {
                continue;
            };
            let Some(mut state) = self.in_states.get(block_index).and_then(Clone::clone) else {
                continue;
            };
            for id in event_ids {
                let access_index = id.raw() as usize;
                let Some(kind) = self
                    .accesses
                    .get(access_index)
                    .map(|access| access.kind.clone())
                else {
                    continue;
                };
                if let MemoryAccessKind::Use { key, .. } = &kind {
                    let stamp = stamp_for_key(&state, key.as_ref());
                    if let Some(MemoryAccess {
                        kind: MemoryAccessKind::Use { stamp: slot, .. },
                        ..
                    }) = self.accesses.get_mut(access_index)
                    {
                        *slot = stamp;
                    }
                }
                transfer_access(&mut state, *id, &kind);
            }
        }
    }
}

struct MemoryEventBuilder<'a> {
    alias: &'a AliasFacts,
    accesses: Vec<MemoryAccess>,
    by_location: BTreeMap<MemoryLocation, Vec<MemoryAccessId>>,
    events_by_block: Vec<Vec<MemoryAccessId>>,
    stored_values: Vec<StoredValueFact>,
}

impl<'a> MemoryEventBuilder<'a> {
    fn new(function: &MirFunction, alias: &'a AliasFacts) -> Self {
        Self {
            alias,
            accesses: Vec::new(),
            by_location: BTreeMap::new(),
            events_by_block: vec![Vec::new(); function.blocks.len()],
            stored_values: Vec::new(),
        }
    }

    fn collect_function(&mut self, function: &MirFunction) {
        for (block_id, block) in function.blocks.iter() {
            self.collect_block(block_id, block);
        }
    }

    fn collect_block(&mut self, block_id: BasicBlockId, block: &BasicBlock) {
        for (index, statement) in block.statements.iter().enumerate() {
            self.collect_statement(
                statement,
                MemoryLocation::Statement {
                    block: block_id.raw(),
                    index,
                },
            );
        }
        self.collect_terminator(
            &block.terminator,
            MemoryLocation::Terminator {
                block: block_id.raw(),
            },
        );
    }

    fn collect_statement(&mut self, statement: &Statement, location: MemoryLocation) {
        visit_statement_read_places(statement, &mut |place| {
            self.push_use(location, self.read_key_for_place(place));
        });
        match statement {
            Statement::Assign { place, rvalue } => {
                self.push_def(
                    location,
                    self.alias.place_clobber(place),
                    stored_rvalue_snapshot(rvalue),
                );
            }
            // A ZeroInit describes a byte range rather than one typed scalar
            // value. Until the footprint analysis proves that it covers
            // exactly one queried scalar, its stored-value fact is Unknown.
            Statement::ZeroInit { place, .. } => self.push_def(
                location,
                self.alias.place_clobber(place),
                StoredValueFact::Unknown,
            ),
            Statement::Store { address, value, .. } => {
                self.push_def(
                    location,
                    self.alias.address_clobber(address),
                    stored_operand_snapshot(value),
                );
            }
            Statement::StorePointer { place, value, .. } => {
                self.push_def(
                    location,
                    self.alias.place_clobber(place),
                    stored_operand_snapshot(value),
                );
            }
        }
    }

    fn collect_terminator(&mut self, terminator: &Terminator, location: MemoryLocation) {
        visit_terminator_read_places(terminator, &mut |place| {
            self.push_use(location, self.read_key_for_place(place));
        });
        if let Terminator::Call { destination, .. } = terminator {
            self.push_def(location, MemoryClobber::Unknown, StoredValueFact::Unknown);
            if let Some(destination) = destination {
                self.push_def(
                    location,
                    self.alias.place_clobber(destination),
                    StoredValueFact::Unknown,
                );
            }
        }
    }

    fn read_key_for_place(&self, place: &Place) -> Option<MemoryKey> {
        self.alias
            .precise_place_key(place)
            .or_else(|| self.alias.exact_place_key(place))
    }

    fn push_use(&mut self, location: MemoryLocation, key: Option<MemoryKey>) {
        self.push_access(
            location,
            MemoryAccessKind::Use {
                stamp: entry_stamp(key.as_ref()),
                key,
            },
            StoredValueFact::Unknown,
        );
    }

    fn push_def(
        &mut self,
        location: MemoryLocation,
        clobber: MemoryClobber,
        stored_value: StoredValueFact,
    ) {
        self.push_access(location, MemoryAccessKind::Def { clobber }, stored_value);
    }

    fn push_access(
        &mut self,
        location: MemoryLocation,
        kind: MemoryAccessKind,
        stored_value: StoredValueFact,
    ) {
        let id = MemoryAccessId(self.accesses.len() as u32);
        self.accesses.push(MemoryAccess { id, location, kind });
        self.stored_values.push(stored_value);
        self.by_location.entry(location).or_default().push(id);
        let block = match location {
            MemoryLocation::Statement { block, .. } | MemoryLocation::Terminator { block } => block,
        };
        if let Some(events) = self.events_by_block.get_mut(block as usize) {
            events.push(id);
        }
    }
}

struct SolvedMemoryStates {
    in_states: Vec<Option<MemoryState>>,
    phi_incomings: BTreeMap<MemoryPhiId, Vec<ReachingMemoryDef>>,
}

#[derive(Default)]
struct MemoryJoinTable {
    ids: BTreeMap<(u32, MemoryChannel), MemoryPhiId>,
    incomings: BTreeMap<MemoryPhiId, Vec<ReachingMemoryDef>>,
    merge_operand_visits: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum MemoryChannel {
    All,
    Unknown,
    Base(MemoryBase),
    Key(MemoryKey),
}

impl MemoryJoinTable {
    fn charge_merge_visits(&mut self, additional: usize) -> Result<(), ()> {
        let Some(next_visits) = self.merge_operand_visits.checked_add(additional) else {
            return Err(());
        };
        if next_visits > MAX_MEMORY_MERGE_OPERAND_VISITS {
            return Err(());
        }
        self.merge_operand_visits = next_visits;
        Ok(())
    }

    fn merge_component(
        &mut self,
        block: BasicBlockId,
        channel: MemoryChannel,
        incomings: &[ReachingMemoryDef],
    ) -> Result<ReachingMemoryDef, ()> {
        self.charge_merge_visits(incomings.len())?;
        let Some(common) = incomings.first().copied() else {
            return Err(());
        };
        let all_common = incomings.iter().all(|def| *def == common);
        if !stable_join_supported_channel(&channel) {
            // PERF: Local and indexed exact keys can number in the hundreds
            // in one loop-heavy MIR function. Base epochs now retain the
            // object-level legality proof, while conservative Unknown exact-
            // key joins avoid a Phi explosion for consumers that still query
            // exact definitions.
            if all_common {
                return Ok(common);
            }
            return Ok(ReachingMemoryDef::Unknown);
        }
        let component = (block.raw(), channel.clone());
        let existing = self.ids.get(&component).copied();
        if existing.is_none() && all_common {
            return Ok(common);
        }

        let id = if let Some(id) = existing {
            id
        } else {
            let Ok(raw) = u32::try_from(self.ids.len()) else {
                return Err(());
            };
            let id = MemoryPhiId(raw);
            self.ids.insert(component, id);
            id
        };
        self.incomings.insert(id, incomings.to_vec());

        // Once a component has observed distinct reaching definitions, keep
        // its stable phi identity even if a later solver round temporarily
        // presents equal operands. This monotone identity makes cyclic CFG
        // fixed points converge without retaining or renumbering operands.
        Ok(ReachingMemoryDef::Phi(id))
    }
}

fn solve_memory_states(
    function: &MirFunction,
    events_by_block: &[Vec<MemoryAccessId>],
    accesses: &[MemoryAccess],
) -> Option<SolvedMemoryStates> {
    let predecessors = unique_predecessors(function)?;
    let mut in_states = vec![None; function.blocks.len()];
    let mut out_states = vec![None; function.blocks.len()];
    let entry = function.entry.raw() as usize;
    if entry >= in_states.len() {
        return None;
    }
    let mut joins = MemoryJoinTable::default();
    let mut queued = vec![false; function.blocks.len()];
    // PERF: A LIFO worklist carries definitions through deep loop paths before
    // revisiting their headers. On the P14B conv2d probe, FIFO pushed block
    // pops to roughly ten times the block count; LIFO cut those pops by ~60%
    // while solving the same equations.
    let mut worklist = Vec::new();
    worklist.push(function.entry);
    queued[entry] = true;
    let mut steps = 0usize;

    while let Some(block_id) = worklist.pop() {
        let Some(next_steps) = steps.checked_add(1) else {
            return None;
        };
        steps = next_steps;
        if steps > MAX_MEMORY_SOLVER_STEPS {
            return None;
        }
        let block_index = block_id.raw() as usize;
        let Some(queued_slot) = queued.get_mut(block_index) else {
            return None;
        };
        *queued_slot = false;

        let next_in = merge_predecessor_states(
            block_id,
            block_id == function.entry,
            predecessors.get(block_index)?,
            &out_states,
            &mut joins,
        )
        .ok()?;
        let Some(next_in) = next_in else {
            continue;
        };
        if let Some(slot) = in_states.get_mut(block_index) {
            *slot = Some(next_in.clone());
        } else {
            return None;
        }
        let next_out = transfer_block_state(next_in, block_index, events_by_block, accesses);
        let out_changed = out_states
            .get(block_index)
            .is_none_or(|current| current.as_ref() != Some(&next_out));
        let Some(out_slot) = out_states.get_mut(block_index) else {
            return None;
        };
        *out_slot = Some(next_out);
        // Incoming definitions can change while the block's outgoing join IDs
        // remain identical. Downstream states compare those stable IDs, so
        // only an ID/state change needs to requeue successors.
        if !out_changed {
            continue;
        }

        let Some(block) = function.blocks.get(block_id) else {
            return None;
        };
        for successor in unique_terminator_successors(&block.terminator) {
            let successor_index = successor.raw() as usize;
            let Some(successor_queued) = queued.get_mut(successor_index) else {
                return None;
            };
            if !*successor_queued {
                *successor_queued = true;
                worklist.push(successor);
            }
        }
    }

    Some(SolvedMemoryStates {
        in_states,
        phi_incomings: joins.incomings,
    })
}

fn unique_predecessors(function: &MirFunction) -> Option<Vec<Vec<BasicBlockId>>> {
    let mut predecessors = vec![Vec::new(); function.blocks.len()];
    for (block_id, block) in function.blocks.iter() {
        for successor in unique_terminator_successors(&block.terminator) {
            let incoming = predecessors.get_mut(successor.raw() as usize)?;
            incoming.push(block_id);
        }
    }
    for incoming in &mut predecessors {
        incoming.sort_by_key(|block| block.raw());
    }
    Some(predecessors)
}

fn merge_predecessor_states(
    block: BasicBlockId,
    include_function_entry: bool,
    predecessors: &[BasicBlockId],
    out_states: &[Option<MemoryState>],
    joins: &mut MemoryJoinTable,
) -> Result<Option<MemoryState>, ()> {
    let entry_state = MemoryState::entry();
    let mut reachable = Vec::new();
    if include_function_entry {
        reachable.push(&entry_state);
    }
    for predecessor in predecessors {
        let Some(state) = out_states
            .get(predecessor.raw() as usize)
            .and_then(Option::as_ref)
        else {
            continue;
        };
        reachable.push(state);
    }
    if reachable.is_empty() {
        return Ok(None);
    }
    // PERF: Most MIR blocks have one reachable incoming edge. Such a block
    // cannot introduce a memory-version merge, so cloning its edge state
    // avoids the O(number-of-tracked-keys) Phi-table work below. On the P14B
    // conv2d compile-time probe, applying the generic merge to these blocks was
    // the dominant cause of the MemorySSA build regression.
    if let [state] = reachable.as_slice() {
        return Ok(Some((*state).clone()));
    }
    // PERF: Reuse one temporary definition buffer for every channel at this
    // join. Loop-heavy MIR can carry hundreds of keys, but join identity needs
    // only the definitions for the channel currently being merged.
    let mut incomings = Vec::with_capacity(reachable.len());
    incomings.extend(reachable.iter().map(|state| state.all()));
    let all = joins.merge_component(block, MemoryChannel::All, &incomings)?;

    incomings.clear();
    incomings.extend(reachable.iter().map(|state| state.unknown()));
    let unknown = joins.merge_component(block, MemoryChannel::Unknown, &incomings)?;

    let mut bases = BTreeSet::new();
    let mut keys = BTreeSet::new();
    for state in &reachable {
        bases.extend(state.bases.keys().copied());
        keys.extend(state.keys.keys().cloned());
    }
    // A previously-created Phi keeps its stable ID even if every current
    // incoming temporarily maps the key back to implicit Entry and would
    // otherwise omit it from the sparse state maps.
    // Count the full-table walk before performing it so oversized analyses
    // become explicitly incomplete rather than bypassing the merge-work cap.
    joins.charge_merge_visits(joins.ids.len())?;
    for ((join_block, channel), _) in &joins.ids {
        if *join_block != block.raw() {
            continue;
        }
        match channel {
            MemoryChannel::Base(base) => {
                bases.insert(*base);
            }
            MemoryChannel::Key(key) => {
                keys.insert(key.clone());
            }
            MemoryChannel::All | MemoryChannel::Unknown => {}
        }
    }
    let mut merged = MemoryState {
        all,
        unknown,
        bases: BTreeMap::new(),
        keys: BTreeMap::new(),
    };
    for base in bases {
        incomings.clear();
        incomings.extend(reachable.iter().map(|state| state.base(base)));
        let def = joins.merge_component(block, MemoryChannel::Base(base), &incomings)?;
        merged.set_base(base, def);
    }
    for key in keys {
        incomings.clear();
        incomings.extend(reachable.iter().map(|state| state.key(&key)));
        let def = joins.merge_component(block, MemoryChannel::Key(key.clone()), &incomings)?;
        merged.set_key(key, def);
    }
    Ok(Some(merged))
}

fn transfer_block_state(
    mut state: MemoryState,
    block_index: usize,
    events_by_block: &[Vec<MemoryAccessId>],
    accesses: &[MemoryAccess],
) -> MemoryState {
    for id in events_by_block.get(block_index).into_iter().flatten() {
        if let Some(access) = accesses.get(id.raw() as usize) {
            transfer_access(&mut state, *id, &access.kind);
        }
    }
    state
}

fn transfer_access(state: &mut MemoryState, id: MemoryAccessId, kind: &MemoryAccessKind) {
    let MemoryAccessKind::Def { clobber } = kind else {
        return;
    };
    let def = ReachingMemoryDef::Access(id);
    state.all = def;
    if clobber.clobbers_unknown() {
        state.unknown = def;
    }
    if let Some(base) = clobber.epoch_base().filter(|base| base.is_precise()) {
        state.set_base(base, def);
    }
    if let Some(key) = clobber.exact_key() {
        state.set_key(key.clone(), def);
    }
}

fn stored_rvalue_snapshot(rvalue: &Rvalue) -> StoredValueFact {
    match rvalue {
        Rvalue::Use(value) => stored_operand_snapshot(value),
        Rvalue::Load(_)
        | Rvalue::LoadPointer { .. }
        | Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_) => StoredValueFact::Unknown,
    }
}

fn stored_operand_snapshot(value: &Operand) -> StoredValueFact {
    match value {
        Operand::Const(value) => StoredValueFact::Proven(*value),
        Operand::Copy(_) | Operand::Move(_) => StoredValueFact::Unknown,
    }
}

fn meet_stored_values(values: impl IntoIterator<Item = StoredValueFact>) -> StoredValueFact {
    let mut common = None;
    for value in values {
        let StoredValueFact::Proven(value) = value else {
            return StoredValueFact::Unknown;
        };
        match &common {
            None => common = Some(value),
            Some(common) if *common == value => {}
            Some(_) => return StoredValueFact::Unknown,
        }
    }
    common.map_or(StoredValueFact::Unknown, StoredValueFact::Proven)
}

fn stable_exact_place_key(alias: &AliasFacts, place: &Place) -> Option<MemoryKey> {
    alias
        .precise_place_key(place)
        .or_else(|| alias.locally_stable_exact_place_key(place))
}

fn stamp_for_key(state: &MemoryState, key: Option<&MemoryKey>) -> MemoryStamp {
    let precise_base = key.map(MemoryKey::base).filter(|base| base.is_precise());
    MemoryStamp {
        unknown: state.unknown(),
        all: precise_base.is_none().then(|| state.all()),
        base: precise_base.map(|base| state.base(base)),
        key: key.map(|key| state.key(key)),
    }
}

fn entry_stamp(key: Option<&MemoryKey>) -> MemoryStamp {
    let precise_base = key.map(MemoryKey::base).filter(|base| base.is_precise());
    MemoryStamp {
        unknown: ReachingMemoryDef::Entry,
        all: precise_base.is_none().then_some(ReachingMemoryDef::Entry),
        base: precise_base.map(|_| ReachingMemoryDef::Entry),
        key: key.map(|_| ReachingMemoryDef::Entry),
    }
}

fn stable_join_supported_channel(channel: &MemoryChannel) -> bool {
    matches!(
        channel,
        MemoryChannel::All
            | MemoryChannel::Unknown
            | MemoryChannel::Base(MemoryBase::Local(_) | MemoryBase::Global(_))
            | MemoryChannel::Key(MemoryKey::Global(_))
    )
}
