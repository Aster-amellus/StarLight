use std::collections::HashMap;

use crate::error::CompileError;
use crate::hir::types::{ConstValue, ScalarType};
use crate::lir::{
    LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement, LirTerminator, VRegId,
};
use crate::mir::{MirBinaryOp, MirUnaryOp};

pub fn run_lir_cleanup(program: &mut LirProgram) -> Result<(), CompileError> {
    for function in &mut program.functions {
        cleanup_function(function);
    }
    Ok(())
}

fn cleanup_function(function: &mut LirFunction) {
    loop {
        let mut changed = false;
        changed |= hoist_repeated_index_bases(function);
        for (_, block) in function.blocks.iter_mut() {
            changed |= cleanup_block(block);
        }
        changed |= remove_dead_vreg_assignments(function);
        if !changed {
            break;
        }
    }
}

fn hoist_repeated_index_bases(function: &mut LirFunction) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let mut rewritten = Vec::with_capacity(block.statements.len());
        for mut statement in block.statements.drain(..) {
            let bases = repeated_index_bases(&statement);
            if bases.is_empty() {
                rewritten.push(statement);
                continue;
            }

            let mut replacements = HashMap::<String, VRegId>::new();
            for (key, place) in bases {
                let Some(element) = index_place_element(&place) else {
                    continue;
                };
                let addr = function.vregs.push(crate::lir::VRegDecl {
                    name: Some("row.addr".to_string()),
                    ty: crate::mir::MirType::Pointer { pointee: element },
                    kind: crate::mir::LocalKind::Temp,
                    source: None,
                });
                replacements.insert(key, addr);
                rewritten.push(LirStatement::Assign {
                    place: LirPlace::VReg(addr),
                    rvalue: LirRvalue::AddressOf(place),
                });
            }

            if replacements.is_empty() {
                rewritten.push(statement);
                continue;
            }
            rewrite_statement_index_bases(&mut statement, &replacements);
            rewritten.push(statement);
            changed = true;
        }
        block.statements = rewritten;
    }
    changed
}

fn repeated_index_bases(statement: &LirStatement) -> Vec<(String, LirPlace)> {
    let mut counts = HashMap::<String, (usize, LirPlace)>::new();
    collect_statement_index_bases(statement, &mut counts);
    let mut bases = counts
        .into_iter()
        .filter_map(|(key, (count, place))| (count > 1).then_some((key, place)))
        .collect::<Vec<_>>();
    bases.sort_by(|lhs, rhs| lhs.0.cmp(&rhs.0));
    bases
}

fn collect_statement_index_bases(
    statement: &LirStatement,
    counts: &mut HashMap<String, (usize, LirPlace)>,
) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            collect_place_index_bases(place, counts);
            collect_rvalue_index_bases(rvalue, counts);
        }
        LirStatement::Store { address, value, .. } => {
            collect_operand_index_bases(address, counts);
            collect_operand_index_bases(value, counts);
        }
        LirStatement::ZeroInit { place, .. } => collect_place_index_bases(place, counts),
    }
}

fn collect_rvalue_index_bases(rvalue: &LirRvalue, counts: &mut HashMap<String, (usize, LirPlace)>) {
    match rvalue {
        LirRvalue::Use(operand) => collect_operand_index_bases(operand, counts),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_index_bases(arg, counts);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_index_bases(lhs, counts);
            collect_operand_index_bases(rhs, counts);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            collect_place_index_bases(place, counts);
        }
    }
}

fn collect_operand_index_bases(
    operand: &LirOperand,
    counts: &mut HashMap<String, (usize, LirPlace)>,
) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            collect_place_index_bases(place, counts);
        }
        LirOperand::Const(_) => {}
    }
}

fn collect_place_index_bases(place: &LirPlace, counts: &mut HashMap<String, (usize, LirPlace)>) {
    match place {
        LirPlace::Index { base, index, .. } => {
            if matches!(base.as_ref(), LirPlace::Index { .. }) {
                let key = place_key(base);
                counts
                    .entry(key)
                    .and_modify(|(count, _)| *count += 1)
                    .or_insert((1, base.as_ref().clone()));
            }
            collect_place_index_bases(base, counts);
            collect_operand_index_bases(index, counts);
        }
        LirPlace::Deref(address) => collect_operand_index_bases(address, counts),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn rewrite_statement_index_bases(
    statement: &mut LirStatement,
    replacements: &HashMap<String, VRegId>,
) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            rewrite_place_index_bases(place, replacements);
            rewrite_rvalue_index_bases(rvalue, replacements);
        }
        LirStatement::Store { address, value, .. } => {
            rewrite_operand_index_bases(address, replacements);
            rewrite_operand_index_bases(value, replacements);
        }
        LirStatement::ZeroInit { place, .. } => rewrite_place_index_bases(place, replacements),
    }
}

fn rewrite_rvalue_index_bases(rvalue: &mut LirRvalue, replacements: &HashMap<String, VRegId>) {
    match rvalue {
        LirRvalue::Use(operand) => rewrite_operand_index_bases(operand, replacements),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            rewrite_operand_index_bases(arg, replacements);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand_index_bases(lhs, replacements);
            rewrite_operand_index_bases(rhs, replacements);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            rewrite_place_index_bases(place, replacements);
        }
    }
}

fn rewrite_operand_index_bases(operand: &mut LirOperand, replacements: &HashMap<String, VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            rewrite_place_index_bases(place, replacements);
        }
        LirOperand::Const(_) => {}
    }
}

fn rewrite_place_index_bases(place: &mut LirPlace, replacements: &HashMap<String, VRegId>) {
    match place {
        LirPlace::Index { base, index, .. } => {
            let key = place_key(base);
            if let Some(addr) = replacements.get(&key).copied() {
                **base = LirPlace::Deref(Box::new(copy_vreg(addr)));
            } else {
                rewrite_place_index_bases(base, replacements);
            }
            rewrite_operand_index_bases(index, replacements);
        }
        LirPlace::Deref(address) => rewrite_operand_index_bases(address, replacements),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn index_place_element(place: &LirPlace) -> Option<ScalarType> {
    match place {
        LirPlace::Index { element, .. } => Some(*element),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) | LirPlace::Deref(_) => {
            None
        }
    }
}

#[derive(Debug, Clone)]
struct CseEntry {
    value: VRegId,
    uses: Vec<VRegId>,
    memory_deps: Vec<MemoryDep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryDep {
    Global(u32),
    FrameObject(u32),
    Unknown,
}

fn cleanup_block(block: &mut crate::lir::LirBlock) -> bool {
    let mut copies = HashMap::<u32, VRegId>::new();
    let mut pure_values = HashMap::<String, CseEntry>::new();
    let mut changed = false;
    for statement in &mut block.statements {
        let before = statement.clone();
        match statement {
            LirStatement::Assign { place, rvalue } => {
                rewrite_rvalue(rvalue, &copies);
                rewrite_place_address_operands(place, &copies);
                simplify_rvalue(rvalue);
                if let LirPlace::VReg(vreg) = place {
                    kill_vreg(*vreg, &mut copies);
                    kill_cse_vreg(*vreg, &mut pure_values);
                    if let Some((key, uses, memory_deps)) = pure_rvalue_key(rvalue) {
                        if let Some(entry) = pure_values.get(&key) {
                            *rvalue = LirRvalue::Use(copy_vreg(entry.value));
                        } else {
                            pure_values.insert(
                                key,
                                CseEntry {
                                    value: *vreg,
                                    uses,
                                    memory_deps,
                                },
                            );
                        }
                    }
                    if let LirRvalue::Use(LirOperand::Copy(src)) = rvalue {
                        if let LirPlace::VReg(src) = src.as_ref() {
                            if *src != *vreg {
                                copies.insert(vreg.raw(), *src);
                            }
                        }
                    }
                } else {
                    kill_cse_memory_write(place, &mut pure_values);
                }
            }
            LirStatement::Store { address, value, .. } => {
                rewrite_operand(address, &copies);
                rewrite_operand(value, &copies);
                kill_all_memory_cse(&mut pure_values);
            }
            LirStatement::ZeroInit { place, .. } => {
                rewrite_place_address_operands(place, &copies);
                kill_cse_memory_write(place, &mut pure_values);
            }
        }
        changed |= *statement != before;
    }
    let before = block.terminator.clone();
    rewrite_terminator(&mut block.terminator, &mut copies);
    changed |= block.terminator != before;
    changed
}

fn assignment_is_self_copy(place: &LirPlace, rvalue: &LirRvalue) -> bool {
    let LirPlace::VReg(dst) = place else {
        return false;
    };
    let LirRvalue::Use(LirOperand::Copy(src)) = rvalue else {
        return false;
    };
    matches!(src.as_ref(), LirPlace::VReg(src) if src == dst)
}

fn remove_dead_vreg_assignments(function: &mut LirFunction) -> bool {
    let mut removed_any = false;
    loop {
        let uses = vreg_use_counts(function);
        let mut changed = false;
        for (_, block) in function.blocks.iter_mut() {
            let old_len = block.statements.len();
            block.statements.retain(|statement| {
                !matches!(
                    statement,
                    LirStatement::Assign {
                        place: LirPlace::VReg(vreg),
                        rvalue,
                    } if assignment_is_self_copy(&LirPlace::VReg(*vreg), rvalue)
                        || uses.get(vreg.raw() as usize).copied().unwrap_or(0) == 0
                            && removable_rvalue(rvalue)
                )
            });
            changed |= block.statements.len() != old_len;
        }
        removed_any |= changed;
        if !changed {
            break;
        }
    }
    removed_any
}

fn simplify_rvalue(rvalue: &mut LirRvalue) -> bool {
    let Some(replacement) = simplified_rvalue(rvalue) else {
        return false;
    };
    *rvalue = replacement;
    true
}

fn simplified_rvalue(rvalue: &LirRvalue) -> Option<LirRvalue> {
    match rvalue {
        LirRvalue::Unary {
            op: MirUnaryOp::Pos,
            arg,
            ..
        } => Some(LirRvalue::Use(arg.clone())),
        LirRvalue::Binary { op, lhs, rhs, ty } if *ty == ScalarType::I32 => {
            simplify_i32_binary(*op, lhs, rhs)
        }
        _ => None,
    }
}

fn simplify_i32_binary(op: MirBinaryOp, lhs: &LirOperand, rhs: &LirOperand) -> Option<LirRvalue> {
    if let (Some(lhs_value), Some(rhs_value)) = (const_i32(lhs), const_i32(rhs)) {
        if let Some(value) = fold_i32_binary(op, lhs_value, rhs_value) {
            return Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(value))));
        }
    }

    match op {
        MirBinaryOp::Add => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 0) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Sub => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Mul => {
            if is_const_i32(lhs, 0) || is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 1) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Div => {
            if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Rem => {
            if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else {
                None
            }
        }
        MirBinaryOp::BitAnd => {
            if is_const_i32(lhs, 0) || is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else if is_const_i32(rhs, -1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, -1) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::BitOr | MirBinaryOp::BitXor => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 0) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Shl | MirBinaryOp::Shr => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Eq | MirBinaryOp::Le | MirBinaryOp::Ge if same_simple_operand(lhs, rhs) => {
            Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(1))))
        }
        MirBinaryOp::Ne | MirBinaryOp::Lt | MirBinaryOp::Gt if same_simple_operand(lhs, rhs) => {
            Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
        }
        MirBinaryOp::And => {
            if is_const_i32(lhs, 0) || is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 1) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Or => {
            if is_const_i32(lhs, 1) || is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(1))))
            } else if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 0) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge => None,
    }
}

fn fold_i32_binary(op: MirBinaryOp, lhs: i32, rhs: i32) -> Option<i32> {
    match op {
        MirBinaryOp::Or => Some(i32::from(lhs != 0 || rhs != 0)),
        MirBinaryOp::And => Some(i32::from(lhs != 0 && rhs != 0)),
        MirBinaryOp::Eq => Some(i32::from(lhs == rhs)),
        MirBinaryOp::Ne => Some(i32::from(lhs != rhs)),
        MirBinaryOp::Lt => Some(i32::from(lhs < rhs)),
        MirBinaryOp::Le => Some(i32::from(lhs <= rhs)),
        MirBinaryOp::Gt => Some(i32::from(lhs > rhs)),
        MirBinaryOp::Ge => Some(i32::from(lhs >= rhs)),
        MirBinaryOp::Add => Some(lhs.wrapping_add(rhs)),
        MirBinaryOp::Sub => Some(lhs.wrapping_sub(rhs)),
        MirBinaryOp::Mul => Some(lhs.wrapping_mul(rhs)),
        MirBinaryOp::Div => {
            if rhs == 0 || (lhs == i32::MIN && rhs == -1) {
                None
            } else {
                Some(lhs / rhs)
            }
        }
        MirBinaryOp::Rem => {
            if rhs == 0 || (lhs == i32::MIN && rhs == -1) {
                None
            } else {
                Some(lhs % rhs)
            }
        }
        MirBinaryOp::BitAnd => Some(lhs & rhs),
        MirBinaryOp::BitOr => Some(lhs | rhs),
        MirBinaryOp::BitXor => Some(lhs ^ rhs),
        MirBinaryOp::Shl => shift_amount(rhs).map(|rhs| lhs.wrapping_shl(rhs)),
        MirBinaryOp::Shr => shift_amount(rhs).map(|rhs| lhs.wrapping_shr(rhs)),
    }
}

fn shift_amount(value: i32) -> Option<u32> {
    (0..32).contains(&value).then_some(value as u32)
}

fn const_i32(operand: &LirOperand) -> Option<i32> {
    match operand {
        LirOperand::Const(ConstValue::I32(value)) => Some(*value),
        LirOperand::Const(ConstValue::F32(_)) | LirOperand::Copy(_) | LirOperand::Move(_) => None,
    }
}

fn is_const_i32(operand: &LirOperand, expected: i32) -> bool {
    const_i32(operand) == Some(expected)
}

fn same_simple_operand(lhs: &LirOperand, rhs: &LirOperand) -> bool {
    match (lhs, rhs) {
        (LirOperand::Const(_), LirOperand::Const(_)) => lhs == rhs,
        (LirOperand::Copy(lhs), LirOperand::Copy(rhs)) => {
            matches!((lhs.as_ref(), rhs.as_ref()), (LirPlace::VReg(a), LirPlace::VReg(b)) if a == b)
        }
        _ => false,
    }
}

fn pure_rvalue_key(rvalue: &LirRvalue) -> Option<(String, Vec<VRegId>, Vec<MemoryDep>)> {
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

fn commutative_op(op: MirBinaryOp) -> bool {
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

fn operand_key(operand: &LirOperand) -> String {
    match operand {
        LirOperand::Const(ConstValue::I32(value)) => format!("i32:{value}"),
        LirOperand::Const(ConstValue::F32(bits)) => format!("f32:{bits}"),
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            format!("place:{}", place_key(place))
        }
    }
}

fn cse_operand_key(operand: &LirOperand) -> Option<String> {
    match operand {
        LirOperand::Const(ConstValue::I32(value)) => Some(format!("i32:{value}")),
        LirOperand::Const(ConstValue::F32(bits)) => Some(format!("f32:{bits}")),
        LirOperand::Copy(place) => Some(format!("place:{}", place_key(place))),
        LirOperand::Move(_) => None,
    }
}

fn place_key(place: &LirPlace) -> String {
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

fn collect_rvalue_vregs(rvalue: &LirRvalue, out: &mut Vec<VRegId>) {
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

fn collect_rvalue_memory_deps(rvalue: &LirRvalue, out: &mut Vec<MemoryDep>) -> Option<()> {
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

fn collect_operand_memory_deps(operand: &LirOperand, out: &mut Vec<MemoryDep>) -> Option<()> {
    match operand {
        LirOperand::Const(_) => Some(()),
        LirOperand::Copy(place) => collect_place_memory_deps(place, out),
        LirOperand::Move(_) => None,
    }
}

fn collect_place_memory_deps(place: &LirPlace, out: &mut Vec<MemoryDep>) -> Option<()> {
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

fn push_memory_dep(out: &mut Vec<MemoryDep>, dep: MemoryDep) {
    if !out.contains(&dep) {
        out.push(dep);
    }
}

fn collect_operand_vregs(operand: &LirOperand, out: &mut Vec<VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => collect_place_vregs(place, out),
        LirOperand::Const(_) => {}
    }
}

fn collect_place_vregs(place: &LirPlace, out: &mut Vec<VRegId>) {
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

fn push_unique_vreg(vregs: &mut Vec<VRegId>, vreg: VRegId) {
    if !vregs.contains(&vreg) {
        vregs.push(vreg);
    }
}

fn kill_cse_vreg(vreg: VRegId, pure_values: &mut HashMap<String, CseEntry>) {
    pure_values.retain(|_, entry| entry.value != vreg && !entry.uses.contains(&vreg));
}

fn kill_cse_memory_write(place: &LirPlace, pure_values: &mut HashMap<String, CseEntry>) {
    match memory_write_dep(place) {
        Some(dep) => pure_values.retain(|_, entry| !entry_killed_by_memory_write(entry, dep)),
        None => kill_all_memory_cse(pure_values),
    }
}

fn memory_write_dep(place: &LirPlace) -> Option<MemoryDep> {
    match place {
        LirPlace::Global(symbol) => Some(MemoryDep::Global(symbol.raw())),
        LirPlace::FrameObject(object) => Some(MemoryDep::FrameObject(object.raw())),
        LirPlace::Index { base, .. } => memory_write_dep(base),
        LirPlace::VReg(_) => None,
        LirPlace::Deref(_) => None,
    }
}

fn entry_killed_by_memory_write(entry: &CseEntry, written: MemoryDep) -> bool {
    entry.memory_deps.contains(&MemoryDep::Unknown) || entry.memory_deps.contains(&written)
}

fn kill_all_memory_cse(pure_values: &mut HashMap<String, CseEntry>) {
    pure_values.retain(|_, entry| entry.memory_deps.is_empty());
}

fn copy_vreg(vreg: VRegId) -> LirOperand {
    LirOperand::Copy(Box::new(LirPlace::VReg(vreg)))
}

fn rewrite_terminator(terminator: &mut LirTerminator, copies: &mut HashMap<u32, VRegId>) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => rewrite_operand(discr, copies),
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, copies);
            }
            if let Some(destination) = destination {
                rewrite_place_address_operands(destination, copies);
                if let LirPlace::VReg(vreg) = destination {
                    kill_vreg(*vreg, copies);
                }
            }
            copies.clear();
        }
        LirTerminator::Return(Some(value)) => rewrite_operand(value, copies),
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

fn rewrite_rvalue(rvalue: &mut LirRvalue, copies: &HashMap<u32, VRegId>) {
    match rvalue {
        LirRvalue::Use(operand) => rewrite_operand(operand, copies),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            rewrite_operand(arg, copies);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, copies);
            rewrite_operand(rhs, copies);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            rewrite_place_address_operands(place, copies);
        }
    }
}

fn rewrite_operand(operand: &mut LirOperand, copies: &HashMap<u32, VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            if let LirPlace::VReg(vreg) = place.as_ref() {
                if let Some(replacement) = copy_target(*vreg, copies) {
                    **place = LirPlace::VReg(replacement);
                    return;
                }
            }
            rewrite_place_address_operands(place, copies);
        }
        LirOperand::Const(_) => {}
    }
}

fn rewrite_place_address_operands(place: &mut LirPlace, copies: &HashMap<u32, VRegId>) {
    match place {
        LirPlace::Deref(address) => rewrite_operand(address, copies),
        LirPlace::Index { base, index, .. } => {
            rewrite_place_address_operands(base, copies);
            rewrite_operand(index, copies);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn copy_target(vreg: VRegId, copies: &HashMap<u32, VRegId>) -> Option<VRegId> {
    let mut current = vreg;
    let mut seen = Vec::new();
    while let Some(next) = copies.get(&current.raw()).copied() {
        if seen.contains(&next.raw()) {
            return Some(current);
        }
        seen.push(current.raw());
        current = next;
    }
    if current == vreg { None } else { Some(current) }
}

fn kill_vreg(vreg: VRegId, copies: &mut HashMap<u32, VRegId>) {
    copies.retain(|dst, src| *dst != vreg.raw() && *src != vreg);
}

fn vreg_use_counts(function: &LirFunction) -> Vec<usize> {
    let mut counts = vec![0; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_uses(statement, &mut counts);
        }
        count_terminator_uses(&block.terminator, &mut counts);
    }
    counts
}

fn count_statement_uses(statement: &LirStatement, counts: &mut [usize]) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            count_rvalue_uses(rvalue, counts);
            count_place_address_uses(place, counts);
        }
        LirStatement::Store { address, value, .. } => {
            count_operand_uses(address, counts);
            count_operand_uses(value, counts);
        }
        LirStatement::ZeroInit { place, .. } => count_place_address_uses(place, counts),
    }
}

fn count_terminator_uses(terminator: &LirTerminator, counts: &mut [usize]) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => count_operand_uses(discr, counts),
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                count_operand_uses(arg, counts);
            }
            if let Some(destination) = destination {
                count_place_address_uses(destination, counts);
            }
        }
        LirTerminator::Return(Some(value)) => count_operand_uses(value, counts),
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

fn count_rvalue_uses(rvalue: &LirRvalue, counts: &mut [usize]) {
    match rvalue {
        LirRvalue::Use(operand) => count_operand_uses(operand, counts),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            count_operand_uses(arg, counts);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            count_operand_uses(lhs, counts);
            count_operand_uses(rhs, counts);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            count_place_address_uses(place, counts);
        }
    }
}

fn count_operand_uses(operand: &LirOperand, counts: &mut [usize]) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            count_place_value_uses(place, counts);
        }
        LirOperand::Const(_) => {}
    }
}

fn count_place_value_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::VReg(vreg) => {
            if let Some(count) = counts.get_mut(vreg.raw() as usize) {
                *count += 1;
            }
        }
        LirPlace::Deref(address) => count_operand_uses(address, counts),
        LirPlace::Index { base, index, .. } => {
            count_place_address_uses(base, counts);
            count_operand_uses(index, counts);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn count_place_address_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::Deref(address) => count_operand_uses(address, counts),
        LirPlace::Index { base, index, .. } => {
            count_place_address_uses(base, counts);
            count_operand_uses(index, counts);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn removable_rvalue(rvalue: &LirRvalue) -> bool {
    match rvalue {
        LirRvalue::Use(_)
        | LirRvalue::Unary { .. }
        | LirRvalue::Binary { .. }
        | LirRvalue::Cast { .. }
        | LirRvalue::AddressOf(_) => true,
        LirRvalue::Load(_) => false,
    }
}
