use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::mir::core::expr::{fold_binary_const, fold_unary_const, operand_const};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, LocalId, LocalKind, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct ConstFold;

impl MirPass for ConstFold {
    fn info(&self) -> PassInfo {
        PassInfo::new("constant-folding")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        for function in &mut program.functions {
            if fold_function(function) {
                changed_functions += 1;
            }
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        Ok(ChangeSet::memory().preserved_if(changed_functions != 0))
    }
}

fn fold_function(function: &mut MirFunction) -> bool {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        changed |= fold_block(block, &local_kinds);
    }
    changed
}

fn fold_block(block: &mut BasicBlock, local_kinds: &[LocalKind]) -> bool {
    let mut consts = vec![None; local_kinds.len()];
    let mut changed = false;
    for statement in &mut block.statements {
        let before = statement.clone();
        fold_statement(statement, local_kinds, &mut consts);
        changed |= *statement != before;
    }
    let before = block.terminator.clone();
    fold_terminator(&mut block.terminator, local_kinds, &mut consts);
    changed || block.terminator != before
}

fn fold_statement(
    statement: &mut Statement,
    local_kinds: &[LocalKind],
    consts: &mut [Option<ConstValue>],
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place_operands(place, consts);
            rewrite_rvalue_operands(rvalue, consts);
            if let Some(value) = fold_rvalue(rvalue) {
                *rvalue = Rvalue::Use(Operand::Const(value));
            }
            update_assigned_place(place, rvalue, local_kinds, consts);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, consts);
            rewrite_operand(value, consts);
            consts.fill(None);
        }
        Statement::StorePointer { place, value, .. } => {
            rewrite_place_operands(place, consts);
            rewrite_operand(value, consts);
            consts.fill(None);
        }
        Statement::ZeroInit { place, .. } => {
            rewrite_place_operands(place, consts);
            consts.fill(None);
        }
    }
}

fn fold_terminator(
    terminator: &mut Terminator,
    _local_kinds: &[LocalKind],
    consts: &mut [Option<ConstValue>],
) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => rewrite_operand(discr, consts),
        Terminator::SwitchInt { discr, .. } => rewrite_operand(discr, consts),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, consts);
            }
            if let Some(destination) = destination {
                rewrite_place_operands(destination, consts);
            }
            consts.fill(None);
        }
        Terminator::Return(value) => {
            if let Some(value) = value {
                rewrite_operand(value, consts);
            }
        }
    }
}

fn update_assigned_place(
    place: &Place,
    rvalue: &Rvalue,
    local_kinds: &[LocalKind],
    consts: &mut [Option<ConstValue>],
) {
    match place {
        Place::Local(local) if is_temp(local_kinds, *local) => {
            consts[local.raw() as usize] = rvalue_const(rvalue);
        }
        Place::Local(_) | Place::Global(_) => {}
        Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => consts.fill(None),
    }
}

fn rewrite_rvalue_operands(rvalue: &mut Rvalue, consts: &[Option<ConstValue>]) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, consts),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => rewrite_operand(arg, consts),
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, consts);
            rewrite_operand(rhs, consts);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            rewrite_place_operands(place, consts)
        }
    }
}

fn rewrite_operand(operand: &mut Operand, consts: &[Option<ConstValue>]) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) => {
            if let Place::Local(local) = place.as_ref() {
                if let Some(value) = const_for_local(consts, *local) {
                    *operand = Operand::Const(value);
                    return;
                }
            }
            rewrite_place_operands(place, consts);
        }
        // Invariant: constant propagation may rewrite address inputs, but it
        // cannot replace the storage whose value is consumed by this operand.
        Operand::Move(place) => rewrite_place_operands(place, consts),
    }
}

fn rewrite_place_operands(place: &mut Place, consts: &[Option<ConstValue>]) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            rewrite_place_operands(base, consts);
            rewrite_operand(index, consts);
        }
    }
}

fn fold_rvalue(rvalue: &Rvalue) -> Option<ConstValue> {
    match rvalue {
        Rvalue::Use(operand) => operand_const(operand),
        Rvalue::Unary { op, arg, ty } => fold_unary_const(*op, operand_const(arg)?, *ty),
        Rvalue::Binary { op, lhs, rhs, ty } => {
            fold_binary_const(*op, operand_const(lhs)?, operand_const(rhs)?, *ty)
        }
        Rvalue::Cast { arg, to, .. } => Some(operand_const(arg)?.cast_to(*to)),
        Rvalue::AddressOf(_) | Rvalue::Load(_) | Rvalue::LoadPointer { .. } => None,
    }
}

fn rvalue_const(rvalue: &Rvalue) -> Option<ConstValue> {
    match rvalue {
        Rvalue::Use(operand) => operand_const(operand),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_)
        | Rvalue::LoadPointer { .. } => None,
    }
}

fn const_for_local(consts: &[Option<ConstValue>], local: LocalId) -> Option<ConstValue> {
    consts.get(local.raw() as usize).copied().flatten()
}

fn is_temp(local_kinds: &[LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == LocalKind::Temp)
}
