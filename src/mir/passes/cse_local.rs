use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalId, LocalKind, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct CseLocal;

#[derive(Debug, Clone)]
struct CachedExpr {
    local: LocalId,
    uses: Vec<LocalId>,
}

impl MirPass for CseLocal {
    fn name(&self) -> &'static str {
        "cse-local"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            eliminate_function(function);
        }
        Ok(())
    }
}

fn eliminate_function(function: &mut MirFunction) {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();
    for (_, block) in function.blocks.iter_mut() {
        eliminate_block(block, &local_kinds);
    }
}

fn eliminate_block(block: &mut BasicBlock, local_kinds: &[LocalKind]) {
    let mut exprs = BTreeMap::<String, CachedExpr>::new();
    for statement in &mut block.statements {
        match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } => {
                kill_local(*local, &mut exprs);
                if !is_temp(local_kinds, *local) {
                    continue;
                }
                if let Some(key) = pure_rvalue_key(rvalue) {
                    if let Some(cached) = exprs.get(&key) {
                        *rvalue = Rvalue::Use(copy_local(cached.local));
                    } else {
                        exprs.insert(
                            key,
                            CachedExpr {
                                local: *local,
                                uses: rvalue_uses(rvalue),
                            },
                        );
                    }
                }
            }
            Statement::Assign { place, .. } => {
                kill_place_write(place, &mut exprs);
            }
            Statement::Store { .. } | Statement::ZeroInit { .. } => {
                exprs.clear();
            }
        }
    }
    if matches!(&block.terminator, Terminator::Call { .. }) {
        exprs.clear();
    }
}

fn pure_rvalue_key(rvalue: &Rvalue) -> Option<String> {
    match rvalue {
        Rvalue::Unary { .. } | Rvalue::Binary { .. } | Rvalue::Cast { .. } => {
            Some(format!("{rvalue:?}"))
        }
        Rvalue::Use(Operand::Const(_)) | Rvalue::AddressOf(_) => Some(format!("{rvalue:?}")),
        Rvalue::Use(Operand::Copy(place)) if matches!(place.as_ref(), Place::Local(_)) => {
            Some(format!("{rvalue:?}"))
        }
        Rvalue::Use(_) | Rvalue::Load(_) => None,
    }
}

fn kill_place_write(place: &Place, exprs: &mut BTreeMap<String, CachedExpr>) {
    match place {
        Place::Local(local) => kill_local(*local, exprs),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => exprs.clear(),
    }
}

fn kill_local(local: LocalId, exprs: &mut BTreeMap<String, CachedExpr>) {
    exprs.retain(|_, cached| cached.local != local && !cached.uses.contains(&local));
}

fn rvalue_uses(rvalue: &Rvalue) -> Vec<LocalId> {
    let mut out = Vec::new();
    match rvalue {
        Rvalue::Use(operand) => collect_operand_uses(operand, &mut out),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_uses(arg, &mut out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_uses(lhs, &mut out);
            collect_operand_uses(rhs, &mut out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => collect_place_uses(place, &mut out),
    }
    out.sort_by_key(|local| local.raw());
    out.dedup();
    out
}

fn collect_operand_uses(operand: &Operand, out: &mut Vec<LocalId>) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => collect_place_uses(place, out),
    }
}

fn collect_place_uses(place: &Place, out: &mut Vec<LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => out.push(*local),
        Place::Global(_) => {}
        Place::Index { base, index, .. } => {
            collect_place_uses(base, out);
            collect_operand_uses(index, out);
        }
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn is_temp(local_kinds: &[LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == LocalKind::Temp)
}
