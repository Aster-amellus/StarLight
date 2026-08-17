use std::collections::{HashMap, HashSet};

use crate::mir::analysis::Cfg;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::reaching_definition::{
    DefLocation, ReachingDefinitionAnalysis, ReachingOrigin,
};
use crate::mir::core::visit::{operand_value_uses_local, place_value_uses_local};
use crate::mir::{LocalId, MirFunction, MirType, Operand, Place, Rvalue, Statement, Terminator};

#[derive(Debug, Clone)]
pub struct SsaLitePlan {
    promotable_scalars: HashSet<LocalId>,
    scalar_address_aliases: HashMap<LocalId, LocalId>,
}

impl SsaLitePlan {
    pub fn new(function: &MirFunction) -> Self {
        let (address_taken, address_counts, alias_defs) = collect_address_facts(function);
        let scalar_address_aliases =
            non_escaping_scalar_address_aliases(function, &address_counts, alias_defs);
        let scalar_address_targets = scalar_address_aliases
            .values()
            .copied()
            .collect::<HashSet<_>>();
        let mut promotable_scalars = HashSet::new();
        for (local_id, local) in function.locals.iter() {
            if (local.object.is_none() || matches!(local.ty, MirType::Pointer { .. }))
                && matches!(
                    local.ty,
                    MirType::I32
                        | MirType::F32
                        | MirType::F64
                        | MirType::Pointer { .. }
                        | MirType::Vector(_)
                        | MirType::Mask(_)
                )
                && (!address_taken.contains(&local_id)
                    || scalar_address_targets.contains(&local_id))
            {
                promotable_scalars.insert(local_id);
            }
        }
        Self {
            promotable_scalars,
            scalar_address_aliases,
        }
    }

    pub fn is_promotable(&self, local: LocalId) -> bool {
        self.promotable_scalars.contains(&local)
    }

    pub fn promotable_scalars(&self) -> &HashSet<LocalId> {
        &self.promotable_scalars
    }

    pub fn scalar_address_alias(&self, pointer: LocalId) -> Option<LocalId> {
        self.scalar_address_aliases.get(&pointer).copied()
    }

    pub fn scalar_address_aliases(&self) -> &HashMap<LocalId, LocalId> {
        &self.scalar_address_aliases
    }
}

type AddressFacts = (
    HashSet<LocalId>,
    HashMap<LocalId, usize>,
    HashMap<LocalId, HashMap<LocalId, usize>>,
);

fn collect_address_facts(function: &MirFunction) -> AddressFacts {
    let mut address_taken = HashSet::<LocalId>::new();
    let mut address_counts = HashMap::<LocalId, usize>::new();
    let mut alias_defs = HashMap::<LocalId, HashMap<LocalId, usize>>::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign {
                place,
                rvalue: Rvalue::AddressOf(addressed),
            } = statement
            else {
                continue;
            };
            collect_address_taken_place(addressed, &mut address_taken);
            let Place::Local(target) = addressed else {
                continue;
            };
            if !function.locals.get(*target).is_some_and(|decl| {
                decl.object.is_none()
                    && matches!(decl.ty, MirType::I32 | MirType::F32 | MirType::F64)
            }) {
                continue;
            }
            *address_counts.entry(*target).or_default() += 1;
            let Place::Local(pointer) = place else {
                continue;
            };
            if function
                .locals
                .get(*pointer)
                .is_some_and(|decl| matches!(decl.ty, MirType::Pointer { .. }))
            {
                alias_defs
                    .entry(*pointer)
                    .or_default()
                    .entry(*target)
                    .and_modify(|count| *count = count.saturating_add(1))
                    .or_insert(1);
            }
        }
    }
    (address_taken, address_counts, alias_defs)
}

fn non_escaping_scalar_address_aliases(
    function: &MirFunction,
    address_counts: &HashMap<LocalId, usize>,
    alias_defs: HashMap<LocalId, HashMap<LocalId, usize>>,
) -> HashMap<LocalId, LocalId> {
    let cfg = Cfg::new(function);
    let alias = AliasFacts::new(function);
    let reaching = ReachingDefinitionAnalysis::new(function, &cfg, &alias);
    let mut valid_aliases = Vec::<(LocalId, LocalId)>::new();
    let mut valid_counts = HashMap::<LocalId, usize>::new();
    for (pointer, target_counts) in alias_defs {
        let Some((target, definition_count)) = single_alias_target(&target_counts) else {
            continue;
        };
        // A parameter has an independently valid entry provenance before any
        // in-function `pointer = &target` definition.  The scan below proves
        // that the address does not escape, but scalar promotion deliberately
        // does not model the implicit parameter definition.
        if function
            .locals
            .get(pointer)
            .is_some_and(|decl| decl.kind == crate::mir::LocalKind::Param)
        {
            continue;
        }
        // The alias substitution is legal only when every actual pointer value
        // use reaches a statement definition assigning this same target.
        // Reaching-definition rejects entry provenance, call destinations,
        // indirect clobbers, and CFG joins that bypass or merge definitions.
        if alias_uses_do_not_escape(function, pointer, target)
            && alias_uses_reach_scalar_address_target(function, &reaching, pointer, target)
        {
            valid_aliases.push((pointer, target));
            *valid_counts.entry(target).or_default() += definition_count;
        }
    }

    valid_aliases
        .into_iter()
        .filter(|(_, target)| address_counts.get(target) == valid_counts.get(target))
        .collect()
}

fn single_alias_target(target_counts: &HashMap<LocalId, usize>) -> Option<(LocalId, usize)> {
    let mut targets = target_counts.iter();
    let (target, count) = targets.next()?;
    targets.next().is_none().then_some((*target, *count))
}

fn alias_uses_reach_scalar_address_target(
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    pointer: LocalId,
    target: LocalId,
) -> bool {
    reaching
        .value_use_points(pointer)
        .iter()
        .copied()
        .all(|point| match reaching.origin_at(function, pointer, point) {
            ReachingOrigin::Unique(definition) => {
                matches!(definition.location, DefLocation::Statement { .. })
                    && matches!(
                        reaching.definition_rvalue(function, definition),
                        Some(Rvalue::AddressOf(Place::Local(addressed))) if *addressed == target
                    )
            }
            ReachingOrigin::EntryParam(_)
            | ReachingOrigin::InitialZero(_)
            | ReachingOrigin::Conflict
            | ReachingOrigin::Unknown(_) => false,
        })
}

fn alias_uses_do_not_escape(function: &MirFunction, pointer: LocalId, target: LocalId) -> bool {
    function.blocks.iter().all(|(_, block)| {
        block
            .statements
            .iter()
            .all(|statement| statement_allows_scalar_alias(statement, pointer, target))
            && terminator_allows_scalar_alias(&block.terminator, pointer)
    })
}

fn statement_allows_scalar_alias(statement: &Statement, pointer: LocalId, target: LocalId) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            if matches!(
                (place, rvalue),
                (Place::Local(local), Rvalue::AddressOf(Place::Local(addressed)))
                    if *local == pointer && *addressed == target
            ) {
                return true;
            }
            if place_value_uses_local(place, pointer)
                && !matches!(place, Place::Deref(local) if *local == pointer)
            {
                return false;
            }
            rvalue_allows_scalar_alias(rvalue, pointer)
        }
        Statement::Store { address, value, .. } => {
            let allowed_pointer_access = matches!(
                address,
                Operand::Copy(place) | Operand::Move(place)
                    if matches!(place.as_ref(), Place::Local(local) if local == &pointer)
            );
            (!operand_value_uses_local(address, pointer) || allowed_pointer_access)
                && operand_allows_scalar_alias_read(value, pointer)
        }
        Statement::StorePointer { place, value, .. } => {
            !place_value_uses_local(place, pointer)
                && operand_allows_scalar_alias_read(value, pointer)
        }
        Statement::ZeroInit { place, .. } => !place_value_uses_local(place, pointer),
    }
}

fn terminator_allows_scalar_alias(terminator: &Terminator, pointer: LocalId) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_allows_scalar_alias_read(discr, pointer),
        Terminator::SwitchInt { discr, .. } => operand_allows_scalar_alias_read(discr, pointer),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter()
                .all(|arg| operand_allows_scalar_alias_read(arg, pointer))
                && destination
                    .as_ref()
                    .is_none_or(|place| !place_value_uses_local(place, pointer))
        }
        Terminator::Return(Some(value)) => operand_allows_scalar_alias_read(value, pointer),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => true,
    }
}

fn rvalue_allows_scalar_alias(rvalue: &Rvalue, pointer: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_allows_scalar_alias_read(operand, pointer),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_allows_scalar_alias_read(arg, pointer)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_allows_scalar_alias_read(lhs, pointer)
                && operand_allows_scalar_alias_read(rhs, pointer)
        }
        Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            place_allows_scalar_alias_read(place, pointer)
        }
        Rvalue::AddressOf(place) => !place_value_uses_local(place, pointer),
    }
}

fn operand_allows_scalar_alias_read(operand: &Operand, pointer: LocalId) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            place_allows_scalar_alias_read(place, pointer)
        }
    }
}

fn place_allows_scalar_alias_read(place: &Place, pointer: LocalId) -> bool {
    matches!(place, Place::Deref(local) if *local == pointer)
        || !place_value_uses_local(place, pointer)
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
