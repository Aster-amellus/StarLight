use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalDecl, LocalId, LocalKind, MirFunction, MirProgram, MirType, Operand, Place,
    Rvalue, Statement, Terminator,
};

pub struct MaterializeRepeatedLoads;

#[derive(Clone)]
struct CachedLoad {
    local: LocalId,
    key: MemoryKey,
    uses: Vec<LocalId>,
}

#[derive(Clone)]
struct SeenLoad {
    key: MemoryKey,
    uses: Vec<LocalId>,
    count: usize,
}

impl MirPass for MaterializeRepeatedLoads {
    fn name(&self) -> &'static str {
        "materialize-repeated-loads"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            materialize_function(function);
        }
        Ok(())
    }
}

fn materialize_function(function: &mut MirFunction) {
    let alias = AliasFacts::new(function);
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let mut block = match function.blocks.get_mut(block_id) {
            Some(block) => std::mem::replace(
                block,
                BasicBlock {
                    statements: Vec::new(),
                    terminator: Terminator::Unreachable,
                },
            ),
            None => continue,
        };
        materialize_block(function, &mut block, &alias);
        if let Some(slot) = function.blocks.get_mut(block_id) {
            *slot = block;
        }
    }
}

fn materialize_block(function: &mut MirFunction, block: &mut BasicBlock, alias: &AliasFacts) {
    let eligible = repeated_stable_loads(block, alias);
    let mut cache = BTreeMap::<String, CachedLoad>::new();
    let mut out = Vec::with_capacity(block.statements.len());
    for mut statement in block.statements.drain(..) {
        match &mut statement {
            Statement::Assign { place, rvalue } => {
                let handled = match place {
                    Place::Local(dst) => {
                        record_or_rewrite_local_load(*dst, rvalue, &eligible, &mut cache, alias)
                    }
                    Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
                };
                if !handled {
                    rewrite_rvalue_loads(function, rvalue, &eligible, &mut cache, &mut out, alias);
                    kill_place_write(place, &mut cache, alias);
                }
            }
            Statement::Store { address, value, .. } => {
                rewrite_operand_load(function, address, &eligible, &mut cache, &mut out, alias);
                rewrite_operand_load(function, value, &eligible, &mut cache, &mut out, alias);
                kill_address_write(address, &mut cache, alias);
            }
            Statement::ZeroInit { place, .. } => {
                kill_place_write(place, &mut cache, alias);
            }
        }
        out.push(statement);
    }
    rewrite_terminator_loads(
        function,
        &mut block.terminator,
        &eligible,
        &mut cache,
        &mut out,
        alias,
    );
    block.statements = out;
}

fn repeated_stable_loads(block: &BasicBlock, alias: &AliasFacts) -> BTreeSet<String> {
    let mut active = BTreeMap::<String, SeenLoad>::new();
    let mut eligible = BTreeSet::new();
    for statement in &block.statements {
        observe_statement_loads(statement, alias, &mut active, &mut eligible);
        match statement {
            Statement::Assign { place, .. } => kill_seen_place_write(place, &mut active, alias),
            Statement::Store { address, .. } => {
                kill_seen_address_write(address, &mut active, alias)
            }
            Statement::ZeroInit { place, .. } => kill_seen_place_write(place, &mut active, alias),
        }
    }
    eligible
}

fn observe_statement_loads(
    statement: &Statement,
    alias: &AliasFacts,
    active: &mut BTreeMap<String, SeenLoad>,
    eligible: &mut BTreeSet<String>,
) {
    match statement {
        Statement::Assign { rvalue, .. } => observe_rvalue_loads(rvalue, alias, active, eligible),
        Statement::Store { address, value, .. } => {
            observe_operand_loads(address, alias, active, eligible);
            observe_operand_loads(value, alias, active, eligible);
        }
        Statement::ZeroInit { .. } => {}
    }
}

fn observe_rvalue_loads(
    rvalue: &Rvalue,
    alias: &AliasFacts,
    active: &mut BTreeMap<String, SeenLoad>,
    eligible: &mut BTreeSet<String>,
) {
    match rvalue {
        Rvalue::Use(operand) => observe_operand_loads(operand, alias, active, eligible),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            observe_operand_loads(arg, alias, active, eligible);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            observe_operand_loads(lhs, alias, active, eligible);
            observe_operand_loads(rhs, alias, active, eligible);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            observe_place_address_loads(place, alias, active, eligible);
        }
    }
}

fn observe_operand_loads(
    operand: &Operand,
    alias: &AliasFacts,
    active: &mut BTreeMap<String, SeenLoad>,
    eligible: &mut BTreeSet<String>,
) {
    let Operand::Copy(place) = operand else {
        return;
    };
    if let Some((key, _)) = cacheable_load(place, alias) {
        let repr = format!("{key:?}");
        let entry = active.entry(repr.clone()).or_insert_with(|| SeenLoad {
            key,
            uses: local_uses_in_place(place),
            count: 0,
        });
        entry.count += 1;
        if entry.count > 1 {
            eligible.insert(repr);
        }
        return;
    }
    observe_place_address_loads(place, alias, active, eligible);
}

fn observe_place_address_loads(
    place: &Place,
    alias: &AliasFacts,
    active: &mut BTreeMap<String, SeenLoad>,
    eligible: &mut BTreeSet<String>,
) {
    if let Place::Index { base, index, .. } = place {
        observe_place_address_loads(base, alias, active, eligible);
        observe_operand_loads(index, alias, active, eligible);
    }
}

fn kill_seen_place_write(
    place: &Place,
    active: &mut BTreeMap<String, SeenLoad>,
    alias: &AliasFacts,
) {
    if let Place::Local(local) = place {
        kill_seen_local(*local, active);
        return;
    }
    let locals = local_uses_in_place(place);
    active.retain(|_, seen| {
        let killed_by_local = seen.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_place(&seen.key, place);
        !killed_by_local && !killed_by_alias
    });
}

fn kill_seen_local(local: LocalId, active: &mut BTreeMap<String, SeenLoad>) {
    active.retain(|_, seen| !seen.uses.contains(&local));
}

fn kill_seen_address_write(
    address: &Operand,
    active: &mut BTreeMap<String, SeenLoad>,
    alias: &AliasFacts,
) {
    let locals = local_uses_in_operand(address);
    active.retain(|_, seen| {
        let killed_by_local = seen.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_address(&seen.key, address);
        !killed_by_local && !killed_by_alias
    });
}

fn record_or_rewrite_local_load(
    dst: LocalId,
    rvalue: &mut Rvalue,
    eligible: &BTreeSet<String>,
    cache: &mut BTreeMap<String, CachedLoad>,
    alias: &AliasFacts,
) -> bool {
    let Rvalue::Use(Operand::Copy(place)) = rvalue else {
        return false;
    };
    let Some((key, _)) = cacheable_load(place, alias) else {
        return false;
    };
    let repr = format!("{key:?}");
    if let Some(cached) = cache.get(&repr) {
        *rvalue = Rvalue::Use(copy_local(cached.local));
        kill_local(dst, cache);
        return true;
    }
    if !eligible.contains(&repr) {
        return false;
    }
    kill_local(dst, cache);
    cache.insert(
        repr,
        CachedLoad {
            local: dst,
            key,
            uses: local_uses_in_place(place),
        },
    );
    true
}

fn rewrite_rvalue_loads(
    function: &mut MirFunction,
    rvalue: &mut Rvalue,
    eligible: &BTreeSet<String>,
    cache: &mut BTreeMap<String, CachedLoad>,
    out: &mut Vec<Statement>,
    alias: &AliasFacts,
) {
    match rvalue {
        Rvalue::Use(operand) => {
            rewrite_operand_load(function, operand, eligible, cache, out, alias)
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand_load(function, arg, eligible, cache, out, alias);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand_load(function, lhs, eligible, cache, out, alias);
            rewrite_operand_load(function, rhs, eligible, cache, out, alias);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place_address_loads(function, place, eligible, cache, out, alias);
        }
    }
}

fn rewrite_terminator_loads(
    function: &mut MirFunction,
    terminator: &mut Terminator,
    eligible: &BTreeSet<String>,
    cache: &mut BTreeMap<String, CachedLoad>,
    out: &mut Vec<Statement>,
    alias: &AliasFacts,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => {
            rewrite_operand_load(function, discr, eligible, cache, out, alias);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand_load(function, arg, eligible, cache, out, alias);
            }
            if let Some(destination) = destination {
                rewrite_place_address_loads(function, destination, eligible, cache, out, alias);
            }
            cache.clear();
        }
        Terminator::Return(Some(value)) => {
            rewrite_operand_load(function, value, eligible, cache, out, alias);
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn rewrite_operand_load(
    function: &mut MirFunction,
    operand: &mut Operand,
    eligible: &BTreeSet<String>,
    cache: &mut BTreeMap<String, CachedLoad>,
    out: &mut Vec<Statement>,
    alias: &AliasFacts,
) {
    let Operand::Copy(place) = operand else {
        return;
    };
    if let Some((key, scalar)) = cacheable_load(place, alias) {
        let repr = format!("{key:?}");
        if let Some(cached) = cache.get(&repr) {
            *operand = copy_local(cached.local);
            return;
        }
        if !eligible.contains(&repr) {
            rewrite_place_address_loads(function, place, eligible, cache, out, alias);
            return;
        }
        let local = push_temp(function, "load.cse", scalar);
        out.push(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Copy(place.clone())),
        });
        cache.insert(
            repr,
            CachedLoad {
                local,
                key,
                uses: local_uses_in_place(place),
            },
        );
        *operand = copy_local(local);
        return;
    }
    rewrite_place_address_loads(function, place, eligible, cache, out, alias);
}

fn cacheable_load(place: &Place, alias: &AliasFacts) -> Option<(MemoryKey, ScalarType)> {
    let scalar = place_element(place)?;
    let key = alias
        .precise_place_key(place)
        .or_else(|| alias.exact_place_key(place))?;
    Some((key, scalar))
}

fn place_element(place: &Place) -> Option<ScalarType> {
    match place {
        Place::Local(_) | Place::Deref(_) | Place::Global(_) => None,
        Place::Index { element, .. } => Some(*element),
    }
}

fn rewrite_place_address_loads(
    function: &mut MirFunction,
    place: &mut Place,
    eligible: &BTreeSet<String>,
    cache: &mut BTreeMap<String, CachedLoad>,
    out: &mut Vec<Statement>,
    alias: &AliasFacts,
) {
    match place {
        Place::Index { base, index, .. } => {
            rewrite_place_address_loads(function, base, eligible, cache, out, alias);
            rewrite_operand_load(function, index, eligible, cache, out, alias);
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}

fn kill_place_write(place: &Place, cache: &mut BTreeMap<String, CachedLoad>, alias: &AliasFacts) {
    if let Place::Local(local) = place {
        kill_local(*local, cache);
        return;
    }
    let locals = local_uses_in_place(place);
    cache.retain(|_, cached| {
        let killed_by_local = cached.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_place(&cached.key, place);
        !killed_by_local && !killed_by_alias
    });
}

fn kill_local(local: LocalId, cache: &mut BTreeMap<String, CachedLoad>) {
    cache.retain(|_, cached| cached.local != local && !cached.uses.contains(&local));
}

fn kill_address_write(
    address: &Operand,
    cache: &mut BTreeMap<String, CachedLoad>,
    alias: &AliasFacts,
) {
    let locals = local_uses_in_operand(address);
    cache.retain(|_, cached| {
        let killed_by_local = cached.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_address(&cached.key, address);
        !killed_by_local && !killed_by_alias
    });
}

fn local_uses_in_operand(operand: &Operand) -> Vec<LocalId> {
    let mut out = Vec::new();
    match operand {
        Operand::Copy(place) | Operand::Move(place) => collect_place_uses(place, &mut out),
        Operand::Const(_) => {}
    }
    out
}

fn local_uses_in_place(place: &Place) -> Vec<LocalId> {
    let mut out = Vec::new();
    collect_place_uses(place, &mut out);
    out
}

fn collect_place_uses(place: &Place, out: &mut Vec<LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => push_unique(out, *local),
        Place::Global(_) => {}
        Place::Index { base, index, .. } => {
            collect_place_uses(base, out);
            for local in local_uses_in_operand(index) {
                push_unique(out, local);
            }
        }
    }
}

fn push_unique(out: &mut Vec<LocalId>, local: LocalId) {
    if !out.contains(&local) {
        out.push(local);
    }
}

fn push_temp(function: &mut MirFunction, name: &str, scalar: ScalarType) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: match scalar {
            ScalarType::I32 => MirType::I32,
            ScalarType::F32 => MirType::F32,
        },
        object: None,
        kind: LocalKind::Temp,
    })
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
