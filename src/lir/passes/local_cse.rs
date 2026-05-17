use std::collections::HashMap;

use super::*;

#[derive(Debug, Clone)]
pub(super) struct CseEntry {
    pub(super) value: VRegId,
    pub(super) uses: Vec<VRegId>,
    pub(super) memory_deps: Vec<MemoryDep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemoryDep {
    Global(u32),
    FrameObject(u32),
    Unknown,
}

pub(super) fn pure_rvalue_key(rvalue: &LirRvalue) -> Option<(String, Vec<VRegId>, Vec<MemoryDep>)> {
    let key = match rvalue {
        LirRvalue::Unary { op, arg, ty } => {
            format!("unary:{op:?}:{ty:?}:{}", cse_operand_key(arg)?)
        }
        LirRvalue::Binary { op, lhs, rhs, ty } => {
            let lhs = cse_operand_key(lhs)?;
            let rhs = cse_operand_key(rhs)?;
            if commutative_op(*op) && rhs < lhs {
                format!("binary:{op:?}:{ty:?}:{rhs}:{lhs}")
            } else {
                format!("binary:{op:?}:{ty:?}:{lhs}:{rhs}")
            }
        }
        LirRvalue::Cast { arg, from, to } => {
            format!("cast:{from:?}:{to:?}:{}", cse_operand_key(arg)?)
        }
        LirRvalue::AddressOf(place) => format!("addr:{}", place_key(place)),
        LirRvalue::Use(_) | LirRvalue::Load(_) => return None,
    };
    let mut uses = Vec::new();
    collect_rvalue_vregs(rvalue, &mut uses);
    let mut memory_deps = Vec::new();
    collect_rvalue_memory_deps(rvalue, &mut memory_deps)?;
    Some((key, uses, memory_deps))
}

pub(super) fn commutative_op(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Add
            | MirBinaryOp::Mul
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor
            | MirBinaryOp::And
            | MirBinaryOp::Or
    )
}

pub(super) fn operand_key(operand: &LirOperand) -> String {
    match operand {
        LirOperand::Const(ConstValue::I32(value)) => format!("i32:{value}"),
        LirOperand::Const(ConstValue::F32(bits)) => format!("f32:{bits}"),
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            format!("place:{}", place_key(place))
        }
    }
}

pub(super) fn cse_operand_key(operand: &LirOperand) -> Option<String> {
    match operand {
        LirOperand::Const(ConstValue::I32(value)) => Some(format!("i32:{value}")),
        LirOperand::Const(ConstValue::F32(bits)) => Some(format!("f32:{bits}")),
        LirOperand::Copy(place) => Some(format!("place:{}", place_key(place))),
        LirOperand::Move(_) => None,
    }
}

pub(super) fn place_key(place: &LirPlace) -> String {
    match place {
        LirPlace::VReg(vreg) => format!("v{}", vreg.raw()),
        LirPlace::FrameObject(object) => format!("fo{}", object.raw()),
        LirPlace::Global(symbol) => format!("global{}", symbol.raw()),
        LirPlace::Deref(address) => format!("deref({})", operand_key(address)),
        LirPlace::Index {
            base,
            index,
            stride,
            element,
        } => format!(
            "index({},{},{stride},{element:?})",
            place_key(base),
            operand_key(index)
        ),
    }
}

pub(super) fn collect_rvalue_vregs(rvalue: &LirRvalue, out: &mut Vec<VRegId>) {
    match rvalue {
        LirRvalue::Use(operand) => collect_operand_vregs(operand, out),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_vregs(arg, out);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_vregs(lhs, out);
            collect_operand_vregs(rhs, out);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            collect_place_vregs(place, out);
        }
    }
}

pub(super) fn collect_rvalue_memory_deps(
    rvalue: &LirRvalue,
    out: &mut Vec<MemoryDep>,
) -> Option<()> {
    match rvalue {
        LirRvalue::Use(operand) => collect_operand_memory_deps(operand, out),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_memory_deps(arg, out)
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_memory_deps(lhs, out)?;
            collect_operand_memory_deps(rhs, out)
        }
        LirRvalue::AddressOf(_) => Some(()),
        LirRvalue::Load(place) => collect_place_memory_deps(place, out),
    }
}

pub(super) fn collect_operand_memory_deps(
    operand: &LirOperand,
    out: &mut Vec<MemoryDep>,
) -> Option<()> {
    match operand {
        LirOperand::Const(_) => Some(()),
        LirOperand::Copy(place) => collect_place_memory_deps(place, out),
        LirOperand::Move(_) => None,
    }
}

pub(super) fn collect_place_memory_deps(place: &LirPlace, out: &mut Vec<MemoryDep>) -> Option<()> {
    match place {
        LirPlace::VReg(_) => Some(()),
        LirPlace::FrameObject(object) => {
            push_memory_dep(out, MemoryDep::FrameObject(object.raw()));
            Some(())
        }
        LirPlace::Global(symbol) => {
            push_memory_dep(out, MemoryDep::Global(symbol.raw()));
            Some(())
        }
        LirPlace::Deref(_) => {
            push_memory_dep(out, MemoryDep::Unknown);
            Some(())
        }
        LirPlace::Index { base, index, .. } => {
            collect_place_memory_deps(base, out)?;
            collect_operand_memory_deps(index, out)
        }
    }
}

pub(super) fn push_memory_dep(out: &mut Vec<MemoryDep>, dep: MemoryDep) {
    if !out.contains(&dep) {
        out.push(dep);
    }
}

pub(super) fn collect_operand_vregs(operand: &LirOperand, out: &mut Vec<VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => collect_place_vregs(place, out),
        LirOperand::Const(_) => {}
    }
}

pub(super) fn collect_place_vregs(place: &LirPlace, out: &mut Vec<VRegId>) {
    match place {
        LirPlace::VReg(vreg) => push_unique_vreg(out, *vreg),
        LirPlace::Deref(address) => collect_operand_vregs(address, out),
        LirPlace::Index { base, index, .. } => {
            collect_place_vregs(base, out);
            collect_operand_vregs(index, out);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

pub(super) fn push_unique_vreg(vregs: &mut Vec<VRegId>, vreg: VRegId) {
    if !vregs.contains(&vreg) {
        vregs.push(vreg);
    }
}

pub(super) fn kill_cse_vreg(vreg: VRegId, pure_values: &mut HashMap<String, CseEntry>) {
    pure_values.retain(|_, entry| entry.value != vreg && !entry.uses.contains(&vreg));
}

pub(super) fn kill_cse_memory_write(place: &LirPlace, pure_values: &mut HashMap<String, CseEntry>) {
    match memory_write_dep(place) {
        Some(dep) => pure_values.retain(|_, entry| !entry_killed_by_memory_write(entry, dep)),
        None => kill_all_memory_cse(pure_values),
    }
}

pub(super) fn memory_write_dep(place: &LirPlace) -> Option<MemoryDep> {
    match place {
        LirPlace::Global(symbol) => Some(MemoryDep::Global(symbol.raw())),
        LirPlace::FrameObject(object) => Some(MemoryDep::FrameObject(object.raw())),
        LirPlace::Index { base, .. } => memory_write_dep(base),
        LirPlace::VReg(_) => None,
        LirPlace::Deref(_) => None,
    }
}

pub(super) fn entry_killed_by_memory_write(entry: &CseEntry, written: MemoryDep) -> bool {
    entry.memory_deps.contains(&MemoryDep::Unknown) || entry.memory_deps.contains(&written)
}

pub(super) fn kill_all_memory_cse(pure_values: &mut HashMap<String, CseEntry>) {
    pure_values.retain(|_, entry| entry.memory_deps.is_empty());
}
