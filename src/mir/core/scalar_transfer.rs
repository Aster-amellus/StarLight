use std::collections::HashMap;

use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::expr::{local_is_plain_i32, operand_const_i32};
use crate::mir::{
    BasicBlock, LocalId, MirBinaryOp, MirFunction, MirUnaryOp, Operand, Place, Rvalue, Statement,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScalarValueId(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarValue {
    Input(LocalId),
    Const(i32),
    Unary {
        op: MirUnaryOp,
        arg: ScalarValueId,
    },
    Binary {
        op: MirBinaryOp,
        lhs: ScalarValueId,
        rhs: ScalarValueId,
    },
}

/// Symbolically executes one straight-line block of total i32 assignments.
///
/// Each `Input` is the value on block entry; `output(local)` is the value after
/// the last assignment. Copies alias an existing node, so consumers can match
/// recurrence equations without depending on temporary names or copy depth.
/// Loads, moves, memory writes, casts, and potentially trapping div/rem are
/// rejected because deleting or replaying such a transfer is not generally
/// valid.
pub(crate) struct ScalarBlockTransfer {
    nodes: Vec<ScalarValue>,
    inputs: HashMap<LocalId, ScalarValueId>,
    outputs: HashMap<LocalId, ScalarValueId>,
}

impl ScalarBlockTransfer {
    pub(crate) fn analyze(function: &MirFunction, block: &BasicBlock) -> Option<Self> {
        let mut transfer = Self {
            nodes: Vec::new(),
            inputs: HashMap::new(),
            outputs: HashMap::new(),
        };
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } = statement
            else {
                return None;
            };
            if !local_is_plain_i32(function, *destination) {
                return None;
            }
            let value = transfer.lower_rvalue(function, rvalue)?;
            transfer.outputs.insert(*destination, value);
        }
        Some(transfer)
    }

    pub(crate) fn output(&self, local: LocalId) -> Option<ScalarValueId> {
        self.outputs.get(&local).copied()
    }

    pub(crate) fn value(&self, id: ScalarValueId) -> ScalarValue {
        self.nodes[id.0]
    }

    fn lower_rvalue(&mut self, function: &MirFunction, rvalue: &Rvalue) -> Option<ScalarValueId> {
        match rvalue {
            Rvalue::Use(operand) => self.lower_operand(function, operand),
            Rvalue::Unary {
                op,
                arg,
                ty: ScalarType::I32,
            } => {
                let arg = self.lower_operand(function, arg)?;
                Some(self.push(ScalarValue::Unary { op: *op, arg }))
            }
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => {
                if matches!(op, MirBinaryOp::Div | MirBinaryOp::Rem)
                    && !matches!(operand_const_i32(rhs), Some(value) if value != 0 && value != -1)
                {
                    return None;
                }
                let lhs = self.lower_operand(function, lhs)?;
                let rhs = self.lower_operand(function, rhs)?;
                Some(self.push(ScalarValue::Binary { op: *op, lhs, rhs }))
            }
            Rvalue::Unary { .. }
            | Rvalue::Binary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_) => None,
        }
    }

    fn lower_operand(
        &mut self,
        function: &MirFunction,
        operand: &Operand,
    ) -> Option<ScalarValueId> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(self.push(ScalarValue::Const(*value))),
            Operand::Copy(place) => {
                let Place::Local(local) = place.as_ref() else {
                    return None;
                };
                if !local_is_plain_i32(function, *local) {
                    return None;
                }
                if let Some(value) = self.outputs.get(local).copied() {
                    return Some(value);
                }
                if let Some(value) = self.inputs.get(local).copied() {
                    return Some(value);
                }
                let value = self.push(ScalarValue::Input(*local));
                self.inputs.insert(*local, value);
                Some(value)
            }
            Operand::Const(_) | Operand::Move(_) => None,
        }
    }

    fn push(&mut self, value: ScalarValue) -> ScalarValueId {
        let id = ScalarValueId(self.nodes.len());
        self.nodes.push(value);
        id
    }
}
