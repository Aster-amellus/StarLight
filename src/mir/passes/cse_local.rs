use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, Operand,
    Place, Rvalue, Statement, Terminator,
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
            eliminate_function(function)?;
        }
        Ok(())
    }
}

fn eliminate_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();
    let address_taken = address_taken_locals(function);
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut exprs = incoming[index].take().unwrap_or_default();
        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            eliminate_block(block, &local_kinds, &address_taken, &mut exprs);
            forward_successors(block)
        };
        for target in targets {
            let target_index = block_index(function, target)?;
            if pred_count[target_index] == 1 && target.raw() > block_id.raw() {
                incoming[target_index] = Some(exprs.clone());
            }
        }
    }
    Ok(())
}

fn eliminate_block(
    block: &mut BasicBlock,
    local_kinds: &[LocalKind],
    address_taken: &BTreeSet<u32>,
    exprs: &mut BTreeMap<String, CachedExpr>,
) {
    for statement in &mut block.statements {
        match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } => {
                kill_local(*local, exprs);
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
                kill_place_write(place, address_taken, exprs);
            }
            Statement::Store { .. } | Statement::ZeroInit { .. } => {
                kill_memory_write(address_taken, exprs);
            }
        }
    }
    if matches!(&block.terminator, Terminator::Call { .. }) {
        exprs.clear();
    }
}

fn predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut pred_count = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for target in successors(block) {
            pred_count[block_index(function, target)?] += 1;
        }
    }
    Ok(pred_count)
}

fn successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn forward_successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Result<usize, CompileError> {
    let index = block_id.raw() as usize;
    if index < function.blocks.len() {
        Ok(index)
    } else {
        Err(CompileError::new(format!(
            "internal error: MIR block bb{} is out of range",
            block_id.raw()
        )))
    }
}

fn pure_rvalue_key(rvalue: &Rvalue) -> Option<String> {
    match rvalue {
        Rvalue::Unary { op, arg, ty } => Some(format!("unary:{op:?}:{ty:?}:{}", operand_key(arg))),
        Rvalue::Binary { op, lhs, rhs, ty } => {
            let mut lhs = operand_key(lhs);
            let mut rhs = operand_key(rhs);
            if is_commutative(*op) && rhs < lhs {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            Some(format!("binary:{op:?}:{ty:?}:{lhs}:{rhs}"))
        }
        Rvalue::Cast { arg, from, to } => {
            Some(format!("cast:{from:?}:{to:?}:{}", operand_key(arg)))
        }
        Rvalue::Use(Operand::Const(_)) | Rvalue::AddressOf(_) => Some(format!("{rvalue:?}")),
        Rvalue::Use(Operand::Copy(place)) if matches!(place.as_ref(), Place::Local(_)) => {
            Some(format!("{rvalue:?}"))
        }
        Rvalue::Use(_) | Rvalue::Load(_) => None,
    }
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

fn operand_key(operand: &Operand) -> String {
    format!("{operand:?}")
}

fn kill_place_write(
    place: &Place,
    address_taken: &BTreeSet<u32>,
    exprs: &mut BTreeMap<String, CachedExpr>,
) {
    match place {
        Place::Local(local) => kill_local(*local, exprs),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
            kill_memory_write(address_taken, exprs);
        }
    }
}

fn kill_memory_write(address_taken: &BTreeSet<u32>, exprs: &mut BTreeMap<String, CachedExpr>) {
    exprs.retain(|_, cached| {
        !address_taken.contains(&cached.local.raw())
            && cached
                .uses
                .iter()
                .all(|local| !address_taken.contains(&local.raw()))
    });
}

fn kill_local(local: LocalId, exprs: &mut BTreeMap<String, CachedExpr>) {
    exprs.retain(|_, cached| cached.local != local && !cached.uses.contains(&local));
}

fn address_taken_locals(function: &MirFunction) -> BTreeSet<u32> {
    let mut locals = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } = statement
            {
                mark_addressed_place(place, &mut locals);
            }
        }
    }
    locals
}

fn mark_addressed_place(place: &Place, out: &mut BTreeSet<u32>) {
    match place {
        Place::Local(local) => {
            out.insert(local.raw());
        }
        Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, .. } => mark_addressed_place(base, out),
    }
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
