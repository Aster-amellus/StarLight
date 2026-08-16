use std::collections::{HashMap, HashSet};

use crate::hir::ConstValue;
use crate::mir::{
    LocalId, LocalKind, MirFunction, MirObjectType, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryKey {
    Local(u32),
    Global(u32),
    DerefLocal(u32),
    ConstIndex { base: MemoryBase, place: PlaceKey },
    ExactPlace { base: MemoryBase, place: PlaceKey },
}

impl MemoryKey {
    pub const fn base(&self) -> MemoryBase {
        match self {
            Self::Local(local) => MemoryBase::Local(*local),
            Self::Global(symbol) => MemoryBase::Global(*symbol),
            Self::DerefLocal(local) => MemoryBase::DerefLocal(*local),
            Self::ConstIndex { base, .. } | Self::ExactPlace { base, .. } => *base,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlaceKey {
    Local(u32),
    Global(u32),
    DerefLocal(u32),
    Index {
        base: Box<PlaceKey>,
        index: OperandKey,
        stride: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OperandKey {
    Const(ConstValue),
    Copy(Box<PlaceKey>),
    Move(Box<PlaceKey>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryBase {
    Local(u32),
    Global(u32),
    DerefLocal(u32),
    Unknown,
}

impl MemoryBase {
    /// Returns whether the base denotes one independently identifiable object.
    pub const fn is_precise(self) -> bool {
        matches!(self, Self::Local(_) | Self::Global(_))
    }
}

/// Static aggregate shapes indexed by alias-analysis object identity.
///
/// Only object metadata is retained; potentially large global initializers
/// remain in the program. Pointer-derived and unknown bases deliberately have
/// no static object.
#[derive(Debug, Clone)]
pub struct StaticObjectFacts {
    globals: HashMap<u32, MirObjectType>,
}

impl StaticObjectFacts {
    pub fn new(program: &MirProgram) -> Self {
        let globals = program
            .globals
            .iter()
            .filter_map(|global| {
                global
                    .object
                    .clone()
                    .map(|object| (global.symbol.raw(), object))
            })
            .collect();
        Self { globals }
    }

    pub fn object<'a>(
        &'a self,
        function: &'a MirFunction,
        base: MemoryBase,
    ) -> Option<&'a MirObjectType> {
        match base {
            MemoryBase::Global(raw) => self.globals.get(&raw),
            MemoryBase::Local(raw) => function.locals.get(LocalId::from_raw(raw))?.object.as_ref(),
            MemoryBase::DerefLocal(_) | MemoryBase::Unknown => None,
        }
    }
}

/// Conservative target descriptor for one memory write.
///
/// `Exact` preserves both the independent MemorySSA key channel and the
/// provenance base used by region alias queries. The `clobbers_unknown` bit
/// records whether the write lacks a precise object and must therefore
/// advance the alias-barrier channel. Every write separately advances the
/// all-writes channel used by imprecise loads. `Base` is used when provenance
/// is known but no stable exact address key exists; `Unknown` is a full memory
/// barrier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryClobber {
    Exact {
        key: MemoryKey,
        base: MemoryBase,
        clobbers_unknown: bool,
    },
    Base(MemoryBase),
    Unknown,
}

impl MemoryClobber {
    pub fn exact_key(&self) -> Option<&MemoryKey> {
        match self {
            Self::Exact { key, .. } => Some(key),
            Self::Base(_) | Self::Unknown => None,
        }
    }

    pub fn clobbers_unknown(&self) -> bool {
        match self {
            Self::Exact {
                clobbers_unknown, ..
            } => *clobbers_unknown,
            Self::Base(base) => !base.is_precise(),
            Self::Unknown => true,
        }
    }

    pub const fn epoch_base(&self) -> Option<MemoryBase> {
        match self {
            Self::Exact { base, .. } | Self::Base(base) => Some(*base),
            Self::Unknown => None,
        }
    }

    pub fn may_clobber(&self, alias: &AliasFacts, key: &MemoryKey) -> bool {
        match self {
            Self::Exact {
                key: clobber_key,
                base,
                ..
            } => match alias.keys_alias(clobber_key, key) {
                AliasResult::NoAlias => false,
                AliasResult::MustAlias => true,
                AliasResult::MayAlias => alias.key_may_alias_base(key, *base),
            },
            Self::Base(base) => alias.key_may_alias_base(key, *base),
            Self::Unknown => true,
        }
    }

    pub fn may_clobber_place(&self, alias: &AliasFacts, place: &Place) -> bool {
        if let Some(key) = alias
            .precise_place_key(place)
            .or_else(|| alias.exact_place_key(place))
        {
            return self.may_clobber(alias, &key);
        }
        match self {
            Self::Exact { base, .. } | Self::Base(base) => {
                alias.bases_alias(*base, alias.place_base(place)) != AliasResult::NoAlias
            }
            Self::Unknown => true,
        }
    }

    fn base(base: MemoryBase) -> Self {
        match base {
            MemoryBase::Unknown => Self::Unknown,
            base => Self::Base(base),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasResult {
    NoAlias,
    MustAlias,
    MayAlias,
}

#[derive(Debug, Clone)]
pub struct AliasFacts {
    locals: Vec<LocalInfo>,
    address_taken: HashSet<LocalId>,
    pointer_bases: Vec<PointerBaseFact>,
}

#[derive(Debug, Clone, Copy)]
struct LocalInfo {
    kind: LocalKind,
    ty: MirType,
    object: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointerBaseFact {
    Unseen,
    Known(MemoryBase),
    Unknown,
}

impl AliasFacts {
    pub fn new(function: &MirFunction) -> Self {
        let locals = function
            .locals
            .iter()
            .map(|(_, local)| LocalInfo {
                kind: local.kind,
                ty: local.ty,
                object: local.object.is_some(),
            })
            .collect::<Vec<_>>();
        let pointer_bases = pointer_base_facts(function, &locals);
        Self {
            locals,
            address_taken: address_taken_locals(function),
            pointer_bases,
        }
    }

    pub fn precise_place_key(&self, place: &Place) -> Option<MemoryKey> {
        match place {
            Place::Local(local) if self.local_is_scalar_value(*local) => {
                Some(MemoryKey::Local(local.raw()))
            }
            Place::Global(symbol) => Some(MemoryKey::Global(symbol.raw())),
            Place::Index { .. } | Place::PointerIndex { .. }
                if place_has_const_index_path(place) =>
            {
                Some(MemoryKey::ConstIndex {
                    base: self.index_root_base(place),
                    place: place_key(place)?,
                })
            }
            Place::Local(_)
            | Place::Deref(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => None,
        }
    }

    pub fn precise_address_key(&self, address: &Operand) -> Option<MemoryKey> {
        let Operand::Copy(place) = address else {
            return None;
        };
        let Place::Local(local) = place.as_ref() else {
            return None;
        };
        Some(MemoryKey::DerefLocal(local.raw()))
    }

    pub fn exact_place_key(&self, place: &Place) -> Option<MemoryKey> {
        match place {
            Place::Local(_) => None,
            Place::Global(_)
            | Place::Deref(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => Some(MemoryKey::ExactPlace {
                base: self.place_base(place),
                place: place_key(place)?,
            }),
        }
    }

    /// Builds an exact dynamic-place key whose address changes only when one
    /// of its explicit scalar locals is redefined.
    ///
    /// This is intentionally narrower than `exact_place_key`: memory-valued
    /// indices, moved indices, and address-taken scalar operands could change
    /// without a visible direct local definition and are therefore rejected.
    pub fn locally_stable_exact_place_key(&self, place: &Place) -> Option<MemoryKey> {
        stable_address_expression(place, self).then(|| self.exact_place_key(place))?
    }

    /// Returns whether redefining `local` invalidates the runtime address
    /// represented by `key`. A top-level scalar key names the value itself,
    /// not an address dependency, and is deliberately excluded.
    pub fn key_address_depends_on_local(&self, key: &MemoryKey, local: LocalId) -> bool {
        memory_key_address_uses_local(key, local.raw())
    }

    pub fn place_base(&self, place: &Place) -> MemoryBase {
        match place {
            Place::Local(local) if self.local_is_address_distinct(*local) => {
                MemoryBase::Local(local.raw())
            }
            Place::Local(_) => MemoryBase::Unknown,
            Place::Global(symbol) => MemoryBase::Global(symbol.raw()),
            Place::Deref(local) => self
                .pointer_base(*local)
                .unwrap_or(MemoryBase::DerefLocal(local.raw())),
            Place::Index { base, .. } | Place::PointerIndex { base, .. } => self.place_base(base),
        }
    }

    pub fn address_base(&self, address: &Operand) -> MemoryBase {
        match address {
            Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
                Place::Local(local) => self
                    .pointer_base(*local)
                    .unwrap_or(MemoryBase::DerefLocal(local.raw())),
                _ => MemoryBase::Unknown,
            },
            Operand::Const(_) => MemoryBase::Unknown,
        }
    }

    /// Describes a direct MIR place write using the same exact-key and
    /// alias-barrier policy as MemorySSA.
    pub fn place_clobber(&self, place: &Place) -> MemoryClobber {
        let key = self
            .precise_place_key(place)
            .or_else(|| self.exact_place_key(place));
        match key {
            Some(key) => MemoryClobber::Exact {
                base: key_base(&key),
                clobbers_unknown: key_needs_unknown_clobber(&key),
                key,
            },
            None => MemoryClobber::base(self.place_base(place)),
        }
    }

    /// Describes a raw-address store. A store through a pointer with proven
    /// object provenance advances that object's epoch; imprecise loads still
    /// observe it through the all-writes channel. Unknown pointer provenance
    /// additionally advances the alias-barrier channel.
    pub fn address_clobber(&self, address: &Operand) -> MemoryClobber {
        match self.precise_address_key(address) {
            Some(key) => {
                let base = self.address_base(address);
                MemoryClobber::Exact {
                    key,
                    base,
                    clobbers_unknown: !base.is_precise(),
                }
            }
            None => MemoryClobber::base(self.address_base(address)),
        }
    }

    pub fn key_may_alias_place(&self, key: &MemoryKey, place: &Place) -> bool {
        if let Some(place_key) = self.precise_place_key(place) {
            return self.keys_alias(key, &place_key) != AliasResult::NoAlias;
        }
        self.key_may_alias_base(key, self.place_base(place))
    }

    pub fn key_may_alias_address(&self, key: &MemoryKey, address: &Operand) -> bool {
        if self.precise_address_key(address).as_ref() == Some(key) {
            return true;
        }
        self.key_may_alias_base(key, self.address_base(address))
    }

    pub fn keys_alias(&self, lhs: &MemoryKey, rhs: &MemoryKey) -> AliasResult {
        if lhs == rhs {
            return AliasResult::MustAlias;
        }
        if let Some(result) = const_index_keys_alias(lhs, rhs) {
            return result;
        }
        self.bases_alias(key_base(lhs), key_base(rhs))
    }

    fn key_may_alias_base(&self, key: &MemoryKey, base: MemoryBase) -> bool {
        self.bases_alias(key_base(key), base) != AliasResult::NoAlias
    }

    /// Conservatively classifies aliasing between two provenance bases.
    pub fn bases_alias(&self, lhs: MemoryBase, rhs: MemoryBase) -> AliasResult {
        match (lhs, rhs) {
            (MemoryBase::Local(lhs), MemoryBase::Local(rhs)) => {
                if lhs == rhs {
                    AliasResult::MustAlias
                } else {
                    AliasResult::NoAlias
                }
            }
            (MemoryBase::Global(lhs), MemoryBase::Global(rhs)) => {
                if lhs == rhs {
                    AliasResult::MayAlias
                } else {
                    AliasResult::NoAlias
                }
            }
            (MemoryBase::Local(_), MemoryBase::Global(_))
            | (MemoryBase::Global(_), MemoryBase::Local(_)) => AliasResult::NoAlias,
            (MemoryBase::Unknown, _) | (_, MemoryBase::Unknown) => AliasResult::MayAlias,
            (MemoryBase::DerefLocal(_), _) | (_, MemoryBase::DerefLocal(_)) => {
                AliasResult::MayAlias
            }
        }
    }

    fn pointer_base(&self, local: LocalId) -> Option<MemoryBase> {
        match self.pointer_bases.get(local.raw() as usize).copied() {
            Some(PointerBaseFact::Known(base)) => Some(base),
            Some(PointerBaseFact::Unseen | PointerBaseFact::Unknown) | None => None,
        }
    }

    fn local_is_scalar_value(&self, local: LocalId) -> bool {
        self.locals.get(local.raw() as usize).is_some_and(|info| {
            !info.object
                && matches!(
                    info.ty,
                    MirType::I32 | MirType::F32 | MirType::Pointer { .. }
                )
                && !self.address_taken.contains(&local)
                && matches!(
                    info.kind,
                    LocalKind::Source
                        | LocalKind::Temp
                        | LocalKind::CompilerFrame
                        | LocalKind::Param
                )
        })
    }

    fn local_is_address_distinct(&self, local: LocalId) -> bool {
        self.locals.get(local.raw() as usize).is_some_and(|info| {
            !self.address_taken.contains(&local)
                && matches!(
                    info.kind,
                    LocalKind::Source
                        | LocalKind::Temp
                        | LocalKind::CompilerFrame
                        | LocalKind::Param
                )
        })
    }

    fn index_root_base(&self, place: &Place) -> MemoryBase {
        match place {
            Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
                self.index_root_base(base)
            }
            _ => self.place_base(place),
        }
    }
}

fn stable_address_expression(place: &Place, alias: &AliasFacts) -> bool {
    match place {
        Place::Local(_) | Place::Global(_) => true,
        Place::Deref(local) => alias.precise_place_key(&Place::Local(*local)).is_some(),
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            stable_address_expression(base, alias) && stable_index_operand(index, alias)
        }
    }
}

fn stable_index_operand(operand: &Operand, alias: &AliasFacts) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => {
            matches!(place.as_ref(), Place::Local(_)) && alias.precise_place_key(place).is_some()
        }
        Operand::Move(_) => false,
    }
}

fn memory_key_address_uses_local(key: &MemoryKey, local: u32) -> bool {
    match key {
        MemoryKey::Local(_) | MemoryKey::Global(_) => false,
        MemoryKey::DerefLocal(actual) => *actual == local,
        MemoryKey::ConstIndex { place, .. } | MemoryKey::ExactPlace { place, .. } => {
            place_key_uses_local(place, local)
        }
    }
}

fn place_key_uses_local(place: &PlaceKey, local: u32) -> bool {
    match place {
        PlaceKey::Local(actual) | PlaceKey::DerefLocal(actual) => *actual == local,
        PlaceKey::Global(_) => false,
        PlaceKey::Index { base, index, .. } => {
            place_key_uses_local(base, local) || operand_key_uses_local(index, local)
        }
    }
}

fn operand_key_uses_local(operand: &OperandKey, local: u32) -> bool {
    match operand {
        OperandKey::Const(_) => false,
        OperandKey::Copy(place) | OperandKey::Move(place) => place_key_uses_local(place, local),
    }
}

fn pointer_base_facts(function: &MirFunction, locals: &[LocalInfo]) -> Vec<PointerBaseFact> {
    let mut facts = locals
        .iter()
        .map(|info| {
            if info.kind == LocalKind::Param && matches!(info.ty, MirType::Pointer { .. }) {
                // A pointer parameter has an arbitrary caller-provided value
                // at function entry. Later assignments may add definitions,
                // but cannot retroactively refine that incoming provenance.
                PointerBaseFact::Unknown
            } else {
                PointerBaseFact::Unseen
            }
        })
        .collect::<Vec<_>>();
    let mut changed = true;
    while changed {
        changed = false;
        for (_, block) in function.blocks.iter() {
            for statement in &block.statements {
                let Statement::Assign {
                    place: Place::Local(dst),
                    rvalue,
                } = statement
                else {
                    continue;
                };
                if !local_is_pointer(locals, *dst) {
                    continue;
                }
                let incoming = rvalue_pointer_base(rvalue, &facts);
                changed |= meet_pointer_base(&mut facts[dst.raw() as usize], incoming);
            }
            if let Terminator::Call {
                destination: Some(Place::Local(dst)),
                ..
            } = &block.terminator
            {
                if local_is_pointer(locals, *dst) {
                    changed |=
                        meet_pointer_base(&mut facts[dst.raw() as usize], PointerBaseFact::Unknown);
                }
            }
        }
    }
    facts
}

fn local_is_pointer(locals: &[LocalInfo], local: LocalId) -> bool {
    locals
        .get(local.raw() as usize)
        .is_some_and(|info| matches!(info.ty, MirType::Pointer { .. }))
}

fn meet_pointer_base(current: &mut PointerBaseFact, incoming: PointerBaseFact) -> bool {
    let next = match (*current, incoming) {
        (PointerBaseFact::Unknown, _) | (_, PointerBaseFact::Unknown) => PointerBaseFact::Unknown,
        (PointerBaseFact::Unseen, fact) => fact,
        (fact, PointerBaseFact::Unseen) => fact,
        (PointerBaseFact::Known(lhs), PointerBaseFact::Known(rhs)) if lhs == rhs => {
            PointerBaseFact::Known(lhs)
        }
        (PointerBaseFact::Known(_), PointerBaseFact::Known(_)) => PointerBaseFact::Unknown,
    };
    if *current == next {
        false
    } else {
        *current = next;
        true
    }
}

fn rvalue_pointer_base(rvalue: &Rvalue, facts: &[PointerBaseFact]) -> PointerBaseFact {
    match rvalue {
        Rvalue::Use(operand) => operand_pointer_base(operand, facts),
        Rvalue::AddressOf(place) => address_of_base_fact(place, facts),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::Load(_)
        | Rvalue::LoadPointer { .. } => PointerBaseFact::Unknown,
    }
}

fn operand_pointer_base(operand: &Operand, facts: &[PointerBaseFact]) -> PointerBaseFact {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_pointer_base(place, facts),
        Operand::Const(_) => PointerBaseFact::Unknown,
    }
}

fn place_pointer_base(place: &Place, facts: &[PointerBaseFact]) -> PointerBaseFact {
    match place {
        Place::Local(local) => facts
            .get(local.raw() as usize)
            .copied()
            .unwrap_or(PointerBaseFact::Unknown),
        // A non-local place used as a value loads pointer bits from memory.
        // The storage object's base does not describe the loaded pointer's
        // pointee, so only AddressOf (handled separately) may establish it.
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => {
            PointerBaseFact::Unknown
        }
    }
}

fn address_of_base_fact(place: &Place, facts: &[PointerBaseFact]) -> PointerBaseFact {
    match place {
        Place::Local(local) => PointerBaseFact::Known(MemoryBase::Local(local.raw())),
        Place::Global(symbol) => PointerBaseFact::Known(MemoryBase::Global(symbol.raw())),
        Place::Deref(local) => facts
            .get(local.raw() as usize)
            .copied()
            .unwrap_or(PointerBaseFact::Unknown),
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            address_of_base_fact(base, facts)
        }
    }
}

fn key_base(key: &MemoryKey) -> MemoryBase {
    key.base()
}

fn key_needs_unknown_clobber(key: &MemoryKey) -> bool {
    match key {
        MemoryKey::Local(_) | MemoryKey::Global(_) => false,
        MemoryKey::DerefLocal(_) => true,
        MemoryKey::ExactPlace { base, .. } => !base.is_precise(),
        MemoryKey::ConstIndex { base, .. } => {
            matches!(base, MemoryBase::DerefLocal(_) | MemoryBase::Unknown)
        }
    }
}

fn const_index_keys_alias(lhs: &MemoryKey, rhs: &MemoryKey) -> Option<AliasResult> {
    let (
        MemoryKey::ConstIndex {
            place: lhs_place, ..
        },
        MemoryKey::ConstIndex {
            place: rhs_place, ..
        },
    ) = (lhs, rhs)
    else {
        return None;
    };
    let lhs_path = const_index_path(lhs_place)?;
    let rhs_path = const_index_path(rhs_place)?;
    if lhs_path.root == rhs_path.root && lhs_path.offset != rhs_path.offset {
        Some(AliasResult::NoAlias)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ConstIndexPath<'a> {
    root: &'a PlaceKey,
    offset: i64,
}

fn const_index_path(place: &PlaceKey) -> Option<ConstIndexPath<'_>> {
    match place {
        PlaceKey::Local(_) | PlaceKey::Global(_) | PlaceKey::DerefLocal(_) => {
            Some(ConstIndexPath {
                root: place,
                offset: 0,
            })
        }
        PlaceKey::Index {
            base,
            index: OperandKey::Const(ConstValue::I32(index)),
            stride,
        } => {
            let base_path = const_index_path(base)?;
            let stride = i64::try_from(*stride).ok()?;
            let delta = i64::from(*index).checked_mul(stride)?;
            Some(ConstIndexPath {
                root: base_path.root,
                offset: base_path.offset.checked_add(delta)?,
            })
        }
        PlaceKey::Index { .. } => None,
    }
}

fn place_key(place: &Place) -> Option<PlaceKey> {
    match place {
        Place::Local(local) => Some(PlaceKey::Local(local.raw())),
        Place::Global(symbol) => Some(PlaceKey::Global(symbol.raw())),
        Place::Deref(local) => Some(PlaceKey::DerefLocal(local.raw())),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Some(PlaceKey::Index {
            base: Box::new(place_key(base)?),
            index: operand_key(index)?,
            stride: place_byte_stride(*stride, element.storage_bytes())?,
        }),
        Place::PointerIndex {
            base,
            index,
            stride,
            ..
        } => Some(PlaceKey::Index {
            base: Box::new(place_key(base)?),
            index: operand_key(index)?,
            stride: place_byte_stride(*stride, 8)?,
        }),
    }
}

fn operand_key(operand: &Operand) -> Option<OperandKey> {
    match operand {
        Operand::Const(value) => Some(OperandKey::Const(*value)),
        Operand::Copy(place) => Some(OperandKey::Copy(Box::new(place_key(place)?))),
        Operand::Move(place) => Some(OperandKey::Move(Box::new(place_key(place)?))),
    }
}

fn place_byte_stride(stride: usize, element_bytes: u64) -> Option<usize> {
    let bytes = usize::try_from(element_bytes).ok()?;
    stride.checked_mul(bytes)
}

fn place_has_const_index_path(place: &Place) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(_) => true,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            matches!(index, Operand::Const(_)) && place_has_const_index_path(base)
        }
        Place::Deref(_) => false,
    }
}

fn address_taken_locals(function: &MirFunction) -> HashSet<LocalId> {
    let mut out = explicitly_addressed_locals(function);
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            match statement {
                Statement::ZeroInit { place, .. } => {
                    collect_address_taken_place(place, &mut out);
                }
                Statement::Assign { .. }
                | Statement::Store { .. }
                | Statement::StorePointer { .. } => {}
            }
        }
        collect_terminator_address_taken(&block.terminator, &mut out);
    }
    out
}

/// Returns local roots whose addresses are explicitly formed by `AddressOf`.
///
/// This is narrower than the conservative address-exposure model used by
/// [`AliasFacts`]: it excludes destinations that merely require evaluating an
/// aggregate address.
pub fn explicitly_addressed_locals(function: &MirFunction) -> HashSet<LocalId> {
    let mut out = HashSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } = statement
            {
                collect_address_taken_place(place, &mut out);
            }
        }
    }
    out
}

fn collect_terminator_address_taken(terminator: &Terminator, out: &mut HashSet<LocalId>) {
    if let Terminator::Call {
        destination: Some(destination),
        ..
    } = terminator
    {
        match destination {
            // A scalar call result is defined from the ABI return register;
            // its address is never exposed to the callee. Indexed destinations
            // still evaluate an aggregate base address after the call.
            Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
                collect_address_taken_place(base, out)
            }
            Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        }
    }
}

fn collect_address_taken_place(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) => {
            out.insert(*local);
        }
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            collect_address_taken_place(base, out)
        }
        Place::Global(_) | Place::Deref(_) => {}
    }
}
