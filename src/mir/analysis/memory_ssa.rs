use std::collections::{BTreeMap, BTreeSet};

use crate::mir::analysis::alias::{AliasFacts, MemoryClobber, MemoryKey};
use crate::mir::core::cfg::unique_terminator_successors;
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemoryPhiId(u32);

impl MemoryPhiId {
    /// Returns the dense analysis-local index used by [`MemorySsaLite::phi`].
    pub fn raw(self) -> u32 {
        self.0
    }
}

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

/// Identifies either synthetic function entry or a reachable unique
/// predecessor feeding a memory phi. A typed entry source avoids sentinel IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryPhiIncoming {
    /// The memory state before the function executes its entry block.
    Entry,
    /// The state carried by a reachable unique predecessor.
    Block(BasicBlockId),
}

/// A block-entry merge for one independent memory-version channel.
///
/// `key == None` denotes the unknown-memory channel. A concrete key denotes
/// the exact direct-global channel currently admitted for Phi construction;
/// the two channels intentionally remain independent.
///
/// Stable identity may retain a Phi whose final operands are equal. Incoming
/// sources are deterministic: synthetic entry first, then unique predecessor
/// blocks in ascending block-ID order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryPhi {
    /// Stable identity retained across fixed-point solver iterations.
    pub id: MemoryPhiId,
    /// Block whose entry state owns this merge.
    pub block: BasicBlockId,
    /// Exact-key channel, or `None` for the unknown-memory channel.
    pub key: Option<MemoryKey>,
    /// Final reaching definition supplied by each reachable incoming source.
    pub incomings: Vec<(MemoryPhiIncoming, ReachingMemoryDef)>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MemoryStamp {
    pub unknown: ReachingMemoryDef,
    pub key: Option<ReachingMemoryDef>,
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
pub struct MemoryAccess {
    pub id: MemoryAccessId,
    pub location: MemoryLocation,
    pub kind: MemoryAccessKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryState {
    unknown: ReachingMemoryDef,
    keys: BTreeMap<MemoryKey, ReachingMemoryDef>,
}

impl MemoryState {
    pub fn entry() -> Self {
        Self {
            unknown: ReachingMemoryDef::Entry,
            keys: BTreeMap::new(),
        }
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
    phis: Vec<MemoryPhi>,
}

// PERF: The solver can retain O(B*A) reaching-definition cells. Preserve that
// admission model for both input and output states, and bound the additional
// O(rounds*edges*channels) merge work separately below.
const MAX_MEMORY_STATE_CELLS: usize = 2_000_000;
const MAX_MEMORY_PHI_OPERANDS: usize = 1_000_000;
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
            .and_then(|cells| cells.checked_mul(2));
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
            phis: solved.phis,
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
            phis: Vec::new(),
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

    /// Returns all stable block-entry memory-version merges.
    pub fn phis(&self) -> &[MemoryPhi] {
        &self.phis
    }

    /// Looks up a memory phi by its stable analysis-local identity.
    pub fn phi(&self, id: MemoryPhiId) -> Option<&MemoryPhi> {
        self.phis.get(id.raw() as usize)
    }

    /// Returns the exact-key and unknown-memory channels for a matching use.
    ///
    /// Both channels are required for scalar global/local motion. Indexed and
    /// range-sensitive motion additionally needs an object/base epoch or an
    /// independent overlap proof; this two-channel stamp alone is not enough.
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
}

impl<'a> MemoryEventBuilder<'a> {
    fn new(function: &MirFunction, alias: &'a AliasFacts) -> Self {
        Self {
            alias,
            accesses: Vec::new(),
            by_location: BTreeMap::new(),
            events_by_block: vec![Vec::new(); function.blocks.len()],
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
        match statement {
            Statement::Assign { place, rvalue } => {
                self.collect_rvalue_uses(rvalue, location);
                self.collect_place_write(place, location);
            }
            Statement::Store { address, value, .. } => {
                self.collect_operand_read(address, location);
                self.collect_operand_read(value, location);
                self.push_def(location, self.alias.address_clobber(address));
            }
            Statement::ZeroInit { place, .. } => self.collect_place_write(place, location),
        }
    }

    fn collect_terminator(&mut self, terminator: &Terminator, location: MemoryLocation) {
        match terminator {
            Terminator::SwitchBool { discr, .. } => self.collect_operand_read(discr, location),
            Terminator::SwitchInt { discr, .. } => self.collect_operand_read(discr, location),
            Terminator::Call {
                args, destination, ..
            } => {
                for arg in args {
                    self.collect_operand_read(arg, location);
                }
                self.push_def(location, MemoryClobber::Unknown);
                if let Some(destination) = destination {
                    self.collect_place_write(destination, location);
                }
            }
            Terminator::Return(Some(value)) => self.collect_operand_read(value, location),
            Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
        }
    }

    fn collect_rvalue_uses(&mut self, rvalue: &Rvalue, location: MemoryLocation) {
        match rvalue {
            Rvalue::Use(operand) => self.collect_operand_read(operand, location),
            Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
                self.collect_operand_read(arg, location);
            }
            Rvalue::Binary { lhs, rhs, .. } => {
                self.collect_operand_read(lhs, location);
                self.collect_operand_read(rhs, location);
            }
            Rvalue::AddressOf(place) => self.collect_place_address_inputs(place, location),
            Rvalue::Load(place) => self.collect_place_read(place, location),
        }
    }

    fn collect_operand_read(&mut self, operand: &Operand, location: MemoryLocation) {
        if let Operand::Copy(place) | Operand::Move(place) = operand {
            self.collect_place_read(place, location);
        }
    }

    fn collect_place_read(&mut self, place: &Place, location: MemoryLocation) {
        self.collect_place_address_inputs(place, location);
        self.push_use(location, self.read_key_for_place(place));
    }

    fn collect_place_write(&mut self, place: &Place, location: MemoryLocation) {
        self.collect_place_address_inputs(place, location);
        self.push_def(location, self.alias.place_clobber(place));
    }

    fn collect_place_address_inputs(&mut self, place: &Place, location: MemoryLocation) {
        match place {
            Place::Local(_) | Place::Global(_) => {}
            Place::Deref(local) => {
                self.push_use(location, self.read_key_for_place(&Place::Local(*local)));
            }
            Place::Index { base, index, .. } => {
                self.collect_place_address_inputs(base, location);
                self.collect_operand_read(index, location);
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
        );
    }

    fn push_def(&mut self, location: MemoryLocation, clobber: MemoryClobber) {
        self.push_access(location, MemoryAccessKind::Def { clobber });
    }

    fn push_access(&mut self, location: MemoryLocation, kind: MemoryAccessKind) {
        let id = MemoryAccessId(self.accesses.len() as u32);
        self.accesses.push(MemoryAccess { id, location, kind });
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
    phis: Vec<MemoryPhi>,
}

#[derive(Default)]
struct MemoryPhiTable {
    ids: BTreeMap<(u32, Option<MemoryKey>), MemoryPhiId>,
    phis: Vec<MemoryPhi>,
    operand_cells: usize,
    merge_operand_visits: usize,
}

impl MemoryPhiTable {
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
        key: Option<MemoryKey>,
        incomings: &[(MemoryPhiIncoming, ReachingMemoryDef)],
    ) -> Result<ReachingMemoryDef, ()> {
        self.charge_merge_visits(incomings.len())?;
        let Some(common) = incomings.first().map(|(_, def)| *def) else {
            return Err(());
        };
        let all_common = incomings.iter().all(|(_, def)| *def == common);
        if !memory_phi_supported_channel(key.as_ref()) {
            // PERF: The P14B consumer queries direct Global keys and proves
            // scalar legality separately. Local and indexed keys can number
            // in the hundreds in one loop-heavy MIR function; retaining their
            // conservative Unknown join avoids Phi explosion until an
            // object/base epoch can make indexed motion a legal consumer.
            if all_common {
                return Ok(common);
            }
            return Ok(ReachingMemoryDef::Unknown);
        }
        let component = (block.raw(), key.clone());
        let existing = self.ids.get(&component).copied();
        if existing.is_none() && all_common {
            return Ok(common);
        }

        let id = if let Some(id) = existing {
            let index = id.raw() as usize;
            let Some(phi) = self.phis.get(index) else {
                return Err(());
            };
            let Some(base_cells) = self.operand_cells.checked_sub(phi.incomings.len()) else {
                return Err(());
            };
            let Some(next_cells) = base_cells.checked_add(incomings.len()) else {
                return Err(());
            };
            if next_cells > MAX_MEMORY_PHI_OPERANDS {
                return Err(());
            }
            let stored_incomings = incomings.to_vec();
            self.operand_cells = next_cells;
            let Some(phi) = self.phis.get_mut(index) else {
                return Err(());
            };
            phi.incomings = stored_incomings;
            id
        } else {
            let Some(next_cells) = self.operand_cells.checked_add(incomings.len()) else {
                return Err(());
            };
            if next_cells > MAX_MEMORY_PHI_OPERANDS {
                return Err(());
            }
            let Ok(raw) = u32::try_from(self.phis.len()) else {
                return Err(());
            };
            let id = MemoryPhiId(raw);
            let stored_incomings = incomings.to_vec();
            self.operand_cells = next_cells;
            self.phis.push(MemoryPhi {
                id,
                block,
                key,
                incomings: stored_incomings,
            });
            self.ids.insert(component, id);
            id
        };

        // Once a component has observed distinct reaching definitions, keep
        // its stable phi identity even if a later solver round temporarily
        // presents equal operands. This monotone identity makes cyclic CFG
        // fixed points converge without renumbering phis.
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
    let mut phis = MemoryPhiTable::default();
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
            &mut phis,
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
        // Phi operands can change while the block's outgoing Phi IDs remain
        // identical. Downstream states refer to those stable IDs and observe
        // the final operands through `phis`, so only an ID/state change needs
        // to requeue successors.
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
        phis: phis.phis,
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
    phis: &mut MemoryPhiTable,
) -> Result<Option<MemoryState>, ()> {
    let entry_state = MemoryState::entry();
    let mut reachable = Vec::new();
    if include_function_entry {
        reachable.push((MemoryPhiIncoming::Entry, &entry_state));
    }
    for predecessor in predecessors {
        let Some(state) = out_states
            .get(predecessor.raw() as usize)
            .and_then(Option::as_ref)
        else {
            continue;
        };
        reachable.push((MemoryPhiIncoming::Block(*predecessor), state));
    }
    if reachable.is_empty() {
        return Ok(None);
    }
    // PERF: Most MIR blocks have one reachable incoming edge. Such a block
    // cannot introduce a memory-version merge, so cloning its edge state
    // avoids the O(number-of-tracked-keys) Phi-table work below. On the P14B
    // conv2d compile-time probe, applying the generic merge to these blocks was
    // the dominant cause of the MemorySSA build regression.
    if let [(.., state)] = reachable.as_slice() {
        return Ok(Some((*state).clone()));
    }
    // PERF: Reuse one buffer for every channel at this join. Loop-heavy MIR can
    // carry hundreds of keys, while only a small scalar-global subset may
    // materialize a Phi and therefore needs an owned operand vector.
    let mut incomings = Vec::with_capacity(reachable.len());
    incomings.extend(
        reachable
            .iter()
            .map(|(source, state)| (*source, state.unknown())),
    );
    let unknown = phis.merge_component(block, None, &incomings)?;

    let mut keys = BTreeSet::new();
    for (_, state) in &reachable {
        keys.extend(state.keys.keys().cloned());
    }
    // A previously-created Phi keeps its stable ID even if every current
    // incoming temporarily maps the key back to implicit Entry and would
    // otherwise omit it from the sparse state maps.
    // Count the full-table walk before performing it so oversized analyses
    // become explicitly incomplete rather than bypassing the merge-work cap.
    phis.charge_merge_visits(phis.ids.len())?;
    keys.extend(phis.ids.iter().filter_map(|((phi_block, key), _)| {
        (*phi_block == block.raw())
            .then_some(key.as_ref())
            .flatten()
            .cloned()
    }));
    let mut merged = MemoryState {
        unknown,
        keys: BTreeMap::new(),
    };
    for key in keys {
        incomings.clear();
        incomings.extend(
            reachable
                .iter()
                .map(|(source, state)| (*source, state.key(&key))),
        );
        let def = phis.merge_component(block, Some(key.clone()), &incomings)?;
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
    if clobber.clobbers_unknown() {
        state.unknown = def;
    }
    if let Some(key) = clobber.exact_key() {
        state.set_key(key.clone(), def);
    }
}

fn stamp_for_key(state: &MemoryState, key: Option<&MemoryKey>) -> MemoryStamp {
    MemoryStamp {
        unknown: state.unknown(),
        key: key.map(|key| state.key(key)),
    }
}

fn entry_stamp(key: Option<&MemoryKey>) -> MemoryStamp {
    MemoryStamp {
        unknown: ReachingMemoryDef::Entry,
        key: key.map(|_| ReachingMemoryDef::Entry),
    }
}

fn memory_phi_supported_channel(key: Option<&MemoryKey>) -> bool {
    key.is_none_or(|key| matches!(key, MemoryKey::Global(_)))
}

#[cfg(test)]
mod tests {
    use super::MemorySsaLite;
    use crate::mir::BasicBlockId;

    #[test]
    fn block_accesses_reject_incomplete_memory_ssa() {
        let memory = MemorySsaLite::empty(1);

        assert!(
            memory
                .accesses_in_block(BasicBlockId::from_raw(0))
                .is_none()
        );
    }
}
