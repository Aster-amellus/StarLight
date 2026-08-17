use crate::hir::symbol::Symbol;
use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::MirObjectType;
use crate::mir::{LocalKind, MirBinaryOp, MirUnaryOp};

pub fn local_kind_text(kind: LocalKind) -> &'static str {
    match kind {
        LocalKind::Param => "param",
        LocalKind::Source => "source",
        LocalKind::Temp => "temp",
        LocalKind::CompilerFrame => "compiler-frame",
        LocalKind::ReturnSlot => "return",
    }
}

pub fn unary_op_text(op: MirUnaryOp) -> &'static str {
    match op {
        MirUnaryOp::Pos => "pos",
        MirUnaryOp::Neg => "neg",
        MirUnaryOp::Not => "not",
    }
}

pub fn binary_op_text(op: MirBinaryOp) -> &'static str {
    match op {
        MirBinaryOp::Or => "or",
        MirBinaryOp::And => "and",
        MirBinaryOp::Eq => "eq",
        MirBinaryOp::Ne => "ne",
        MirBinaryOp::Lt => "lt",
        MirBinaryOp::Le => "le",
        MirBinaryOp::Gt => "gt",
        MirBinaryOp::Ge => "ge",
        MirBinaryOp::Add => "add",
        MirBinaryOp::Sub => "sub",
        MirBinaryOp::Mul => "mul",
        MirBinaryOp::Div => "div",
        MirBinaryOp::Rem => "rem",
        MirBinaryOp::BitAnd => "bitand",
        MirBinaryOp::BitOr => "bitor",
        MirBinaryOp::BitXor => "bitxor",
        MirBinaryOp::Shl => "shl",
        MirBinaryOp::Shr => "shr",
    }
}

pub fn dump_words(symbol: &Symbol, words: &[u32], out: &mut String) {
    let scalar = symbol
        .array
        .as_ref()
        .map(|array| array.element)
        .or_else(|| symbol.ty.scalar())
        .unwrap_or(ScalarType::I32);
    if words.len() == 1 && symbol.array.is_none() {
        out.push_str(&word_text(words[0], scalar));
        return;
    }
    out.push('[');
    for (index, word) in words.iter().copied().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&word_text(word, scalar));
    }
    out.push(']');
}

pub fn dump_bytes(bytes: &[u8], out: &mut String) {
    out.push('[');
    for (index, byte) in bytes.iter().copied().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("0x{byte:02x}"));
    }
    out.push(']');
}

pub fn object_text(object: &MirObjectType, fallback: String) -> String {
    if object.dims.is_empty() {
        fallback
    } else {
        object.display()
    }
}

fn word_text(word: u32, scalar: ScalarType) -> String {
    match scalar {
        ScalarType::I32 => ConstValue::I32(word as i32).dump(),
        ScalarType::F32 => ConstValue::F32(word).dump(),
        ScalarType::F64 => ConstValue::F64(u64::from(word)).dump(),
        ScalarType::CInteger(_) => ConstValue::I32(word as i32).dump(),
    }
}
