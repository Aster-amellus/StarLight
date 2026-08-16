use std::collections::{BTreeMap, HashSet};

use crate::error::CompileError;
use crate::mir::analysis::alias::explicitly_addressed_locals;
use crate::mir::core::cfg::{block_index, forward_successors, predecessor_counts};
use crate::mir::core::expr::copy_local;
use crate::mir::core::visit::{rvalue_contains_move, visit_rvalue_locals};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, Operand, Place, Rvalue,
    Statement, Terminator,
};

pub struct CseLocal;

#[derive(Debug, Clone)]
struct CachedExpr {
    local: LocalId,
    uses: Vec<LocalId>,
    memory_deps: Vec<MemoryDep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryDep {
    Local(u32),
    Global(u32),
    Unknown,
}

impl MirPass for CseLocal {
    fn info(&self) -> PassInfo {
        PassInfo::new("local-cse")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        for function in &mut program.functions {
            if !eliminate_function(function)?.is_empty() {
                changed_functions += 1;
            }
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        Ok(ChangeSet::address_values().preserved_if(changed_functions != 0))
    }
}

fn eliminate_function(function: &mut MirFunction) -> Result<ChangeSet, CompileError> {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();
    let address_taken = explicitly_addressed_locals(function);
    let local_objects = function
        .locals
        .iter()
        .filter_map(|(local, declaration)| declaration.object.is_some().then_some(local))
        .collect::<HashSet<_>>();
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut changed = false;
    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut exprs = incoming[index].take().unwrap_or_default();
        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            changed |= eliminate_block(
                block,
                &local_kinds,
                &local_objects,
                &address_taken,
                &mut exprs,
            );
            forward_successors(block)
        };
        for target in targets {
            let target_index = block_index(function, target)?;
            if pred_count[target_index] == 1 && target.raw() > block_id.raw() {
                incoming[target_index] = Some(exprs.clone());
            }
        }
    }
    Ok(if changed {
        ChangeSet::address_values()
    } else {
        ChangeSet::none()
    })
}

fn eliminate_block(
    block: &mut BasicBlock,
    local_kinds: &[LocalKind],
    local_objects: &HashSet<LocalId>,
    address_taken: &HashSet<LocalId>,
    exprs: &mut BTreeMap<Rvalue, CachedExpr>,
) -> bool {
    let mut changed = false;
    for statement in &mut block.statements {
        let before = statement.clone();
        match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } => {
                let uses = rvalue_uses(rvalue);
                kill_local(*local, exprs);
                if !is_temp(local_kinds, *local) || uses.contains(local) {
                    continue;
                }
                if let Some((key, memory_deps)) = pure_rvalue_key(rvalue, local_objects) {
                    if let Some(cached) = exprs.get(&key) {
                        *rvalue = Rvalue::Use(copy_local(cached.local));
                    } else {
                        exprs.insert(
                            key,
                            CachedExpr {
                                local: *local,
                                uses,
                                memory_deps,
                            },
                        );
                    }
                }
            }
            Statement::Assign { place, .. } => {
                kill_place_write(place, local_objects, address_taken, exprs);
            }
            Statement::Store { .. } => {
                kill_unknown_memory_write(address_taken, exprs);
            }
            Statement::StorePointer { place, .. } => {
                kill_place_write(place, local_objects, address_taken, exprs);
            }
            Statement::ZeroInit { place, .. } => {
                kill_place_write(place, local_objects, address_taken, exprs);
            }
        }
        changed |= *statement != before;
    }
    if matches!(&block.terminator, Terminator::Call { .. }) {
        exprs.clear();
    }
    changed
}

fn pure_rvalue_key(
    rvalue: &Rvalue,
    local_objects: &HashSet<LocalId>,
) -> Option<(Rvalue, Vec<MemoryDep>)> {
    // Invariant: local CSE models value and memory dependencies, not storage
    // consumption. A Move-bearing expression therefore has no reusable key.
    if rvalue_contains_move(rvalue) {
        return None;
    }
    let key = match rvalue {
        Rvalue::Unary { .. } => Some(rvalue.clone()),
        Rvalue::Binary { op, lhs, rhs, ty } => {
            let mut lhs = lhs.clone();
            let mut rhs = rhs.clone();
            if is_commutative(*op) && rhs < lhs {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            Some(Rvalue::Binary {
                op: *op,
                lhs,
                rhs,
                ty: *ty,
            })
        }
        Rvalue::Cast { .. } => Some(rvalue.clone()),
        Rvalue::Use(Operand::Const(_)) | Rvalue::AddressOf(_) => Some(rvalue.clone()),
        Rvalue::Use(Operand::Copy(place)) if matches!(place.as_ref(), Place::Local(_)) => {
            Some(rvalue.clone())
        }
        Rvalue::Use(_) | Rvalue::Load(_) | Rvalue::LoadPointer { .. } => None,
    }?;
    let mut memory_deps = Vec::new();
    collect_rvalue_memory_deps(rvalue, local_objects, &mut memory_deps);
    Some((key, memory_deps))
}

fn is_commutative(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Add
            | MirBinaryOp::Mul
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor
    )
}

fn kill_place_write(
    place: &Place,
    local_objects: &HashSet<LocalId>,
    address_taken: &HashSet<LocalId>,
    exprs: &mut BTreeMap<Rvalue, CachedExpr>,
) {
    match place {
        Place::Local(local) => kill_local(*local, exprs),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => {
            match memory_write_dep(place, local_objects) {
                Some(dep) => kill_exact_memory_write(dep, exprs),
                None => kill_unknown_memory_write(address_taken, exprs),
            }
        }
    }
}

fn kill_unknown_memory_write(
    address_taken: &HashSet<LocalId>,
    exprs: &mut BTreeMap<Rvalue, CachedExpr>,
) {
    exprs.retain(|_, cached| {
        !address_taken.contains(&cached.local)
            && cached
                .uses
                .iter()
                .all(|local| !address_taken.contains(local))
            && cached.memory_deps.is_empty()
    });
}

fn kill_exact_memory_write(dep: MemoryDep, exprs: &mut BTreeMap<Rvalue, CachedExpr>) {
    exprs.retain(|_, cached| {
        !cached.memory_deps.contains(&MemoryDep::Unknown) && !cached.memory_deps.contains(&dep)
    });
}

fn memory_write_dep(place: &Place, local_objects: &HashSet<LocalId>) -> Option<MemoryDep> {
    match place {
        Place::Local(local) if local_objects.contains(local) => Some(MemoryDep::Local(local.raw())),
        Place::Global(symbol) => Some(MemoryDep::Global(symbol.raw())),
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            memory_write_dep(base, local_objects)
        }
        Place::Deref(_) => None,
        Place::Local(_) => None,
    }
}

fn kill_local(local: LocalId, exprs: &mut BTreeMap<Rvalue, CachedExpr>) {
    exprs.retain(|_, cached| cached.local != local && !cached.uses.contains(&local));
}

fn rvalue_uses(rvalue: &Rvalue) -> Vec<LocalId> {
    let mut out = Vec::new();
    visit_rvalue_locals(rvalue, &mut |local| out.push(local));
    out.sort_by_key(|local| local.raw());
    out.dedup();
    out
}

fn collect_rvalue_memory_deps(
    rvalue: &Rvalue,
    local_objects: &HashSet<LocalId>,
    out: &mut Vec<MemoryDep>,
) {
    match rvalue {
        Rvalue::Use(operand) => collect_operand_memory_deps(operand, local_objects, out),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_memory_deps(arg, local_objects, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_memory_deps(lhs, local_objects, out);
            collect_operand_memory_deps(rhs, local_objects, out);
        }
        Rvalue::AddressOf(place) => collect_place_address_memory_deps(place, local_objects, out),
        Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            collect_place_memory_deps(place, local_objects, out);
        }
    }
}

fn collect_operand_memory_deps(
    operand: &Operand,
    local_objects: &HashSet<LocalId>,
    out: &mut Vec<MemoryDep>,
) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => {
            collect_place_memory_deps(place, local_objects, out)
        }
    }
}

fn collect_place_address_memory_deps(
    place: &Place,
    local_objects: &HashSet<LocalId>,
    out: &mut Vec<MemoryDep>,
) {
    let (Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. }) = place else {
        return;
    };
    collect_place_address_memory_deps(base, local_objects, out);
    // PERF: Reusing an indexed address avoids rebuilding its address chain, but
    // only while every memory-valued index has the same memory version. Track
    // those inputs without treating the final addressed object as a load.
    collect_operand_memory_deps(index, local_objects, out);
}

fn collect_place_memory_deps(
    place: &Place,
    local_objects: &HashSet<LocalId>,
    out: &mut Vec<MemoryDep>,
) {
    match place {
        Place::Local(local) if local_objects.contains(local) => {
            push_memory_dep(out, MemoryDep::Local(local.raw()));
        }
        Place::Local(_) => {}
        Place::Global(symbol) => push_memory_dep(out, MemoryDep::Global(symbol.raw())),
        Place::Deref(_) => push_memory_dep(out, MemoryDep::Unknown),
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            collect_place_memory_deps(base, local_objects, out);
            collect_operand_memory_deps(index, local_objects, out);
        }
    }
}

fn push_memory_dep(out: &mut Vec<MemoryDep>, dep: MemoryDep) {
    if !out.contains(&dep) {
        out.push(dep);
    }
}

fn is_temp(local_kinds: &[LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == LocalKind::Temp)
}
