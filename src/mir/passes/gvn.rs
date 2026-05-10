use std::collections::HashMap;

use crate::error::CompileError;
use crate::hir::types::ConstValue;
use crate::mir::{
    LocalKind, MirBinaryOp, MirFunction, MirUnaryOp, Operand, Place, Rvalue, Statement,
};
use crate::mir::analysis::Cfg;

use super::MirPass;

pub struct Gvn;

impl Default for Gvn {
    fn default() -> Self {
        Self
    }
}

impl MirPass for Gvn {
    fn name(&self) -> &'static str {
        "Gvn"
    }

    fn run(&mut self, program: &mut crate::mir::MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            self.gvn_function(function)?;
        }
        Ok(())
    }
}

impl Gvn {
    fn gvn_function(&self, function: &mut MirFunction) -> Result<(), CompileError> {
        let cfg = Cfg::new(function);

        let block_ids: Vec<_> = function.blocks.ids().collect();

        for block_id in block_ids {
            let block = function.blocks.get(block_id).ok_or_else(|| {
                CompileError::new("internal error: missing block in GVN")
            })?;

            let mut value_numbers: HashMap<u32, u32> = HashMap::new();
            let mut rev_map: HashMap<u32, ValueKey> = HashMap::new();
            let mut next_vn = 1u32;

            let block_predecessors: Vec<_> = cfg.predecessors(block_id).to_vec();
            if block_predecessors.len() == 1 {
                let pred_id = block_predecessors[0];
                if let Some(pred_block) = function.blocks.get(pred_id) {
                    let pred_stmt_count = pred_block.statements.len();
                    let total_capacity = pred_stmt_count + block.statements.len();
                    value_numbers.reserve(total_capacity);
                    rev_map.reserve(total_capacity);
                }
            }

            let mut new_statements = Vec::new();
            for stmt in &block.statements {
                match stmt {
                    Statement::Assign { place, rvalue } => {
                        if let Place::Local(local) = place {
                            if let Some(vn) = self.value_number_of_rvalue(
                                rvalue,
                                &value_numbers,
                                &mut rev_map,
                                &mut next_vn,
                            ) {
                                value_numbers.insert(local.raw(), vn);
                                if let Some(existing) = rev_map.get(&vn) {
                                    if let ValueKey::Local(existing_raw) = existing {
                                        if *existing_raw != local.raw()
                                            && function.locals.get(*local).is_some_and(|l| l.kind == LocalKind::Temp)
                                        {
                                            continue;
                                        }
                                    }
                                }
                                rev_map.insert(vn, ValueKey::Local(local.raw()));
                            }
                        }
                        new_statements.push(stmt.clone());
                    }
                    Statement::Store { .. } | Statement::ZeroInit { .. } => {
                        value_numbers.clear();
                        rev_map.clear();
                        new_statements.push(stmt.clone());
                    }
                }
            }

            let block_mut = function.blocks.get_mut(block_id).ok_or_else(|| {
                CompileError::new("internal error: missing block in GVN")
            })?;
            block_mut.statements = new_statements;
        }
        Ok(())
    }

    fn value_number_of_rvalue(
        &self,
        rvalue: &Rvalue,
        numbers: &HashMap<u32, u32>,
        rev_map: &mut HashMap<u32, ValueKey>,
        next_vn: &mut u32,
    ) -> Option<u32> {
        let key = match rvalue {
            Rvalue::Use(Operand::Const(ConstValue::I32(v))) => ValueKey::Const(*v),
            Rvalue::Use(Operand::Const(ConstValue::F32(b))) => ValueKey::FConst(*b),
            Rvalue::Use(Operand::Copy(place)) | Rvalue::Use(Operand::Move(place)) => {
                if let Place::Local(local) = place.as_ref() {
                    let vn = numbers.get(&local.raw()).copied()?;
                    ValueKey::Local(vn)
                } else {
                    return None;
                }
            }
            Rvalue::Binary { op, lhs, rhs, .. } => {
                if matches!(op, MirBinaryOp::And | MirBinaryOp::Or) {
                    return None;
                }
                let a = self.operand_vn(lhs, numbers)?;
                let b = self.operand_vn(rhs, numbers)?;
                let (a, b) = if is_commutative(*op) && a > b { (b, a) } else { (a, b) };
                ValueKey::Binary(*op, a, b)
            }
            Rvalue::Unary { op, arg, .. } => {
                let a = self.operand_vn(arg, numbers)?;
                ValueKey::Unary(*op, a)
            }
            Rvalue::Cast { .. } => return None,
            Rvalue::AddressOf(Place::Global(sym)) => ValueKey::Global(sym.raw()),
            Rvalue::AddressOf(_) | Rvalue::Load(_) => return None,
        };

        let vn = *next_vn;
        *next_vn += 1;
        let simplified = simplify_key(&key, rev_map);
        rev_map.insert(vn, simplified);
        Some(vn)
    }

    fn operand_vn(&self, op: &Operand, numbers: &HashMap<u32, u32>) -> Option<u32> {
        match op {
            Operand::Const(ConstValue::I32(_)) | Operand::Const(ConstValue::F32(_)) => Some(0),
            Operand::Copy(place) | Operand::Move(place) => {
                if let Place::Local(local) = place.as_ref() {
                    numbers.get(&local.raw()).copied()
                } else {
                    None
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum ValueKey {
    Const(i32),
    FConst(u32),
    Local(u32),
    Global(u32),
    Binary(MirBinaryOp, u32, u32),
    Unary(MirUnaryOp, u32),
}

fn simplify_key(key: &ValueKey, rev_map: &HashMap<u32, ValueKey>) -> ValueKey {
    match key {
        ValueKey::Binary(MirBinaryOp::Add, a, _) => {
            rev_map.get(a).cloned().unwrap_or_else(|| key.clone())
        }
        ValueKey::Binary(MirBinaryOp::Sub, a, b) if a == b => ValueKey::Const(0),
        ValueKey::Unary(MirUnaryOp::Not, a) => {
            if let Some(ValueKey::Unary(MirUnaryOp::Not, inner)) = rev_map.get(a) {
                rev_map.get(inner).cloned().unwrap_or_else(|| key.clone())
            } else {
                key.clone()
            }
        }
        value => value.clone(),
    }
}

fn is_commutative(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Add
            | MirBinaryOp::Mul
            | MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor
    )
}
