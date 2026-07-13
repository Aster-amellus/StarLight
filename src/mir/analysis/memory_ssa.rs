use std::collections::BTreeMap;

use crate::mir::analysis::alias::{AliasFacts, MemoryBase, MemoryKey};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryLocation {
    Statement { block: u32, index: usize },
    Terminator { block: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReachingMemoryDef {
    Entry,
    Access(MemoryAccessId),
    Unknown,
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
        key: Option<MemoryKey>,
        clobbers_unknown: bool,
    },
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

    fn join_into(&mut self, incoming: &Self) -> bool {
        let mut changed = false;
        let next_unknown = join_reaching_def(self.unknown, incoming.unknown);
        if next_unknown != self.unknown {
            self.unknown = next_unknown;
            changed = true;
        }

        let mut keys = self.keys.keys().cloned().collect::<Vec<_>>();
        for key in incoming.keys.keys() {
            if !keys.contains(key) {
                keys.push(key.clone());
            }
        }

        for key in keys {
            let next = join_reaching_def(self.key(&key), incoming.key(&key));
            if next != self.key(&key) {
                self.set_key(key, next);
                changed = true;
            }
        }

        changed
    }
}

#[derive(Debug, Clone)]
pub struct MemorySsaLite {
    complete: bool,
    accesses: Vec<MemoryAccess>,
    by_location: BTreeMap<MemoryLocation, Vec<MemoryAccessId>>,
    events_by_block: Vec<Vec<MemoryAccessId>>,
    in_states: Vec<Option<MemoryState>>,
}

const MAX_MEMORY_STATE_CELLS: usize = 1_000_000;

impl MemorySsaLite {
    pub fn new(function: &MirFunction, alias: &AliasFacts) -> Self {
        let mut builder = MemoryEventBuilder::new(function, alias);
        builder.collect_function(function);
        let state_cells = function.blocks.len().checked_mul(builder.accesses.len());
        if state_cells.is_none_or(|cells| cells > MAX_MEMORY_STATE_CELLS) {
            return Self::empty(function.blocks.len());
        }

        let in_states = solve_memory_states(function, &builder.events_by_block, &builder.accesses);
        let mut this = Self {
            complete: true,
            accesses: builder.accesses,
            by_location: builder.by_location,
            events_by_block: builder.events_by_block,
            in_states,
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
        }
    }

    pub fn accesses(&self) -> &[MemoryAccess] {
        &self.accesses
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

    pub fn key_use_def_at(
        &self,
        location: MemoryLocation,
        expected_key: &MemoryKey,
    ) -> Option<ReachingMemoryDef> {
        self.accesses_at(location).find_map(|access| {
            let MemoryAccessKind::Use {
                key: Some(key),
                stamp,
            } = &access.kind
            else {
                return None;
            };
            (key == expected_key).then_some(stamp.key).flatten()
        })
    }

    pub fn key_def_at(
        &self,
        location: MemoryLocation,
        expected_key: &MemoryKey,
    ) -> Option<ReachingMemoryDef> {
        self.accesses_at(location).find_map(|access| {
            let MemoryAccessKind::Def { key: Some(key), .. } = &access.kind else {
                return None;
            };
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
                self.push_def(location, self.alias.precise_address_key(address), true);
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
                self.push_def(location, None, true);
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
        let key = self.write_key_for_place(place);
        let clobbers_unknown = key.as_ref().is_none_or(key_needs_unknown_clobber);
        self.push_def(location, key, clobbers_unknown);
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

    fn write_key_for_place(&self, place: &Place) -> Option<MemoryKey> {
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

    fn push_def(
        &mut self,
        location: MemoryLocation,
        key: Option<MemoryKey>,
        clobbers_unknown: bool,
    ) {
        self.push_access(
            location,
            MemoryAccessKind::Def {
                key,
                clobbers_unknown,
            },
        );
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

fn solve_memory_states(
    function: &MirFunction,
    events_by_block: &[Vec<MemoryAccessId>],
    accesses: &[MemoryAccess],
) -> Vec<Option<MemoryState>> {
    let mut in_states = vec![None; function.blocks.len()];
    let entry = function.entry.raw() as usize;
    if entry >= in_states.len() {
        return in_states;
    }
    in_states[entry] = Some(MemoryState::entry());
    let mut worklist = vec![function.entry];

    while let Some(block_id) = worklist.pop() {
        let block_index = block_id.raw() as usize;
        let Some(mut state) = in_states.get(block_index).and_then(Clone::clone) else {
            continue;
        };
        for id in events_by_block.get(block_index).into_iter().flatten() {
            if let Some(access) = accesses.get(id.raw() as usize) {
                transfer_access(&mut state, *id, &access.kind);
            }
        }

        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        for successor in unique_terminator_successors(&block.terminator) {
            let successor_index = successor.raw() as usize;
            if successor_index >= in_states.len() {
                continue;
            }
            let changed = match &mut in_states[successor_index] {
                Some(current) => current.join_into(&state),
                slot @ None => {
                    *slot = Some(state.clone());
                    true
                }
            };
            if changed {
                worklist.push(successor);
            }
        }
    }

    in_states
}

fn transfer_access(state: &mut MemoryState, id: MemoryAccessId, kind: &MemoryAccessKind) {
    let MemoryAccessKind::Def {
        key,
        clobbers_unknown,
    } = kind
    else {
        return;
    };
    let def = ReachingMemoryDef::Access(id);
    if *clobbers_unknown {
        state.unknown = def;
    }
    if let Some(key) = key {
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

fn join_reaching_def(lhs: ReachingMemoryDef, rhs: ReachingMemoryDef) -> ReachingMemoryDef {
    if lhs == rhs {
        lhs
    } else {
        ReachingMemoryDef::Unknown
    }
}

fn key_needs_unknown_clobber(key: &MemoryKey) -> bool {
    match key {
        MemoryKey::Local(_) | MemoryKey::Global(_) => false,
        MemoryKey::DerefLocal(_) | MemoryKey::ExactPlace { .. } => true,
        MemoryKey::ConstIndex { base, .. } => {
            matches!(base, MemoryBase::DerefLocal(_) | MemoryBase::Unknown)
        }
    }
}
