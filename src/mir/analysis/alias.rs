use std::collections::HashSet;

use crate::mir::{
    LocalId, LocalKind, MirFunction, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryKey {
    Local(u32),
    Global(u32),
    DerefLocal(u32),
    ConstIndex { base: MemoryBase, repr: String },
    ExactPlace { base: MemoryBase, repr: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryBase {
    Local(u32),
    Global(u32),
    DerefLocal(u32),
    Unknown,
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
}

#[derive(Debug, Clone, Copy)]
struct LocalInfo {
    kind: LocalKind,
    ty: MirType,
    object: bool,
}

impl AliasFacts {
    pub fn new(function: &MirFunction) -> Self {
        Self {
            locals: function
                .locals
                .iter()
                .map(|(_, local)| LocalInfo {
                    kind: local.kind,
                    ty: local.ty,
                    object: local.object.is_some(),
                })
                .collect(),
            address_taken: address_taken_locals(function),
        }
    }

    pub fn precise_place_key(&self, place: &Place) -> Option<MemoryKey> {
        match place {
            Place::Local(local) if self.local_is_scalar_value(*local) => {
                Some(MemoryKey::Local(local.raw()))
            }
            Place::Global(symbol) => Some(MemoryKey::Global(symbol.raw())),
            Place::Index { .. } if place_has_const_index_path(place) => {
                Some(MemoryKey::ConstIndex {
                    base: self.index_root_base(place),
                    repr: format!("{place:?}"),
                })
            }
            Place::Local(_) | Place::Deref(_) | Place::Index { .. } => None,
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
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
                Some(MemoryKey::ExactPlace {
                    base: self.place_base(place),
                    repr: format!("{place:?}"),
                })
            }
        }
    }

    pub fn place_base(&self, place: &Place) -> MemoryBase {
        match place {
            Place::Local(local) if self.local_is_address_distinct(*local) => {
                MemoryBase::Local(local.raw())
            }
            Place::Local(_) => MemoryBase::Unknown,
            Place::Global(symbol) => MemoryBase::Global(symbol.raw()),
            Place::Deref(local) => MemoryBase::DerefLocal(local.raw()),
            Place::Index { base, .. } => self.place_base(base),
        }
    }

    pub fn address_base(&self, address: &Operand) -> MemoryBase {
        match address {
            Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
                Place::Local(local) => MemoryBase::DerefLocal(local.raw()),
                _ => MemoryBase::Unknown,
            },
            Operand::Const(_) => MemoryBase::Unknown,
        }
    }

    pub fn key_may_alias_place(&self, key: &MemoryKey, place: &Place) -> bool {
        if self.precise_place_key(place).as_ref() == Some(key) {
            return true;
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
        self.bases_alias(key_base(lhs), key_base(rhs))
    }

    fn key_may_alias_base(&self, key: &MemoryKey, base: MemoryBase) -> bool {
        self.bases_alias(key_base(key), base) != AliasResult::NoAlias
    }

    fn bases_alias(&self, lhs: MemoryBase, rhs: MemoryBase) -> AliasResult {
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
                    LocalKind::Source | LocalKind::Temp | LocalKind::Param
                )
        })
    }

    fn local_is_address_distinct(&self, local: LocalId) -> bool {
        self.locals.get(local.raw() as usize).is_some_and(|info| {
            !self.address_taken.contains(&local)
                && matches!(
                    info.kind,
                    LocalKind::Source | LocalKind::Temp | LocalKind::Param
                )
        })
    }

    fn index_root_base(&self, place: &Place) -> MemoryBase {
        match place {
            Place::Index { base, .. } => self.index_root_base(base),
            _ => self.place_base(place),
        }
    }
}

fn key_base(key: &MemoryKey) -> MemoryBase {
    match key {
        MemoryKey::Local(local) => MemoryBase::Local(*local),
        MemoryKey::Global(symbol) => MemoryBase::Global(*symbol),
        MemoryKey::DerefLocal(local) => MemoryBase::DerefLocal(*local),
        MemoryKey::ConstIndex { base, .. } | MemoryKey::ExactPlace { base, .. } => *base,
    }
}

fn place_has_const_index_path(place: &Place) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(_) => true,
        Place::Index { base, index, .. } => {
            matches!(index, Operand::Const(_)) && place_has_const_index_path(base)
        }
        Place::Deref(_) => false,
    }
}

fn address_taken_locals(function: &MirFunction) -> HashSet<LocalId> {
    let mut out = HashSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            match statement {
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                }
                | Statement::ZeroInit { place, .. } => collect_address_taken_place(place, &mut out),
                Statement::Assign { .. } | Statement::Store { .. } => {}
            }
        }
        collect_terminator_address_taken(&block.terminator, &mut out);
    }
    out
}

fn collect_terminator_address_taken(terminator: &Terminator, out: &mut HashSet<LocalId>) {
    if let Terminator::Call {
        destination: Some(destination),
        ..
    } = terminator
    {
        collect_address_taken_place(destination, out);
    }
}

fn collect_address_taken_place(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) => {
            out.insert(*local);
        }
        Place::Index { base, .. } => collect_address_taken_place(base, out),
        Place::Global(_) | Place::Deref(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::Arena;
    use crate::hir::symbol::{FunctionSig, SymbolId};
    use crate::hir::types::{ConstValue, HirType, ScalarType};
    use crate::mir::{BasicBlock, BasicBlockId, LocalDecl, MirObjectType};

    #[test]
    fn proves_distinct_globals_do_not_alias() {
        let function = empty_function();
        let alias = AliasFacts::new(&function);
        let lhs = MemoryKey::Global(0);
        let rhs = MemoryKey::Global(1);

        assert_eq!(alias.keys_alias(&lhs, &rhs), AliasResult::NoAlias);
    }

    #[test]
    fn keeps_deref_local_may_alias_conservative() {
        let function = empty_function();
        let alias = AliasFacts::new(&function);
        let global = MemoryKey::Global(0);
        let deref = MemoryKey::DerefLocal(0);

        assert_eq!(alias.keys_alias(&global, &deref), AliasResult::MayAlias);
    }

    #[test]
    fn constant_indices_have_precise_keys_with_structured_base() {
        let mut function = empty_function();
        let local = function.locals.push(LocalDecl {
            name: Some("arr".to_string()),
            ty: MirType::Pointer {
                pointee: ScalarType::I32,
            },
            object: Some(MirObjectType {
                element: ScalarType::I32,
                dims: vec![4],
            }),
            kind: LocalKind::Source,
        });
        let alias = AliasFacts::new(&function);
        let place = Place::Index {
            base: Box::new(Place::Local(local)),
            index: Operand::Const(ConstValue::I32(1)),
            stride: 1,
            element: ScalarType::I32,
        };
        let key = alias.precise_place_key(&place).unwrap();

        assert_eq!(key_base(&key), MemoryBase::Local(local.raw()));
        assert_eq!(alias.keys_alias(&key, &key), AliasResult::MustAlias);
    }

    fn empty_function() -> MirFunction {
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals: Arena::new(),
            blocks: {
                let mut blocks = Arena::new();
                blocks.push(BasicBlock {
                    statements: Vec::new(),
                    terminator: Terminator::Return(None),
                });
                blocks
            },
            entry: BasicBlockId::from_raw(0),
        }
    }
}
