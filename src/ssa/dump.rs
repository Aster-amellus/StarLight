use crate::hir::symbol::{Symbol, SymbolId};
use crate::hir::tree::GlobalInit;
use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::{LocalId, LocalKind, MirBinaryOp, MirGlobal, MirUnaryOp};

use super::tree::{
    SsaBlockId, SsaCallDestination, SsaFunction, SsaIncoming, SsaOperand, SsaPhi, SsaPlace,
    SsaProgram, SsaRvalue, SsaStatement, SsaTerminator, SsaValueDecl, SsaValueId, SsaValueOrigin,
};

pub trait SsaDump {
    fn dump_ssa(&self, out: &mut String);
}

pub fn dump_ssa(program: &SsaProgram) -> String {
    let mut out = String::new();
    program.dump_ssa(&mut out);
    out
}

impl SsaDump for SsaProgram {
    fn dump_ssa(&self, out: &mut String) {
        out.push_str("ssa module\n\n");
        for global in &self.globals {
            dump_global(self, global, out);
        }
        if !self.globals.is_empty() && !self.functions.is_empty() {
            out.push('\n');
        }
        for (index, function) in self.functions.iter().enumerate() {
            dump_function(self, function, out);
            if index + 1 < self.functions.len() {
                out.push('\n');
            }
        }
    }
}

fn dump_global(program: &SsaProgram, global: &MirGlobal, out: &mut String) {
    let Some(symbol) = program.symbols.get(global.symbol) else {
        out.push_str("global <invalid>\n");
        return;
    };
    let qualifier = if symbol.is_const { "const" } else { "var" };
    out.push_str("global ");
    out.push_str(qualifier);
    out.push(' ');
    out.push_str(&symbol.name);
    out.push_str(": ");
    if let Some(object) = &global.object {
        out.push_str(&object.display());
    } else {
        out.push_str(&global.ty.name());
    }
    match &global.init {
        GlobalInit::Zero => out.push_str(" = zero"),
        GlobalInit::ConstWords(words) => {
            out.push_str(" = ");
            dump_words(symbol, words, out);
        }
    }
    out.push('\n');
}

fn dump_function(program: &SsaProgram, function: &SsaFunction, out: &mut String) {
    out.push_str("ssa fn ");
    out.push_str(&symbol_name(program, function.symbol));
    out.push('(');
    for (index, param) in function.sig.params.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push('%');
        out.push_str(&index.to_string());
        out.push_str(": ");
        out.push_str(&param.ty.name());
    }
    out.push_str(") -> ");
    out.push_str(&function.sig.ret.name());
    out.push_str(" {\n");
    out.push_str("  values:\n");
    for (id, value) in function.values.iter() {
        dump_value(id, value, out);
    }
    out.push('\n');
    for (id, block) in function.blocks.iter() {
        out.push_str("  ");
        out.push_str(&block_name(id));
        out.push_str(":\n");
        for phi in &block.phis {
            out.push_str("    ");
            dump_phi(phi, out);
            out.push('\n');
        }
        for statement in &block.statements {
            out.push_str("    ");
            dump_statement(program, function, statement, out);
            out.push('\n');
        }
        out.push_str("    ");
        dump_terminator(program, function, &block.terminator, out);
        out.push('\n');
    }
    out.push_str("}\n");
}

fn dump_value(id: SsaValueId, value: &SsaValueDecl, out: &mut String) {
    out.push_str("    ");
    out.push_str(&value_name(id));
    out.push_str(": ");
    out.push_str(&value.ty.name());
    out.push_str(" ; ");
    out.push_str(local_kind_text(value.kind));
    if let Some(local) = value.source {
        out.push(' ');
        out.push_str(&local_name(local));
    }
    out.push_str(" ; ");
    out.push_str(&origin_text(value.origin));
    out.push('\n');
}

fn dump_phi(phi: &SsaPhi, out: &mut String) {
    out.push_str(&value_name(phi.dst));
    out.push_str(" = phi ");
    out.push_str(&local_name(phi.source));
    out.push_str(" [");
    for (index, incoming) in phi.incomings.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        dump_incoming(*incoming, out);
    }
    out.push(']');
}

fn dump_incoming(incoming: SsaIncoming, out: &mut String) {
    out.push_str(&block_name(incoming.block));
    out.push_str(": ");
    out.push_str(&value_name(incoming.value));
}

fn dump_statement(
    program: &SsaProgram,
    function: &SsaFunction,
    statement: &SsaStatement,
    out: &mut String,
) {
    match statement {
        SsaStatement::Assign { dst, rvalue } => {
            out.push_str(&value_name(*dst));
            out.push_str(" = ");
            out.push_str(&rvalue_text(program, function, rvalue));
        }
        SsaStatement::AssignPlace { place, rvalue } => {
            out.push_str(&place_text(program, function, place));
            out.push_str(" = ");
            out.push_str(&rvalue_text(program, function, rvalue));
        }
        SsaStatement::Store { address, value, ty } => {
            out.push_str("store.");
            out.push_str(ty.name());
            out.push(' ');
            out.push_str(&operand_text(program, function, address));
            out.push_str(", ");
            out.push_str(&operand_text(program, function, value));
        }
        SsaStatement::ZeroInit {
            place,
            elements,
            element,
        } => {
            out.push_str("zero_init.");
            out.push_str(element.name());
            out.push(' ');
            out.push_str(&place_text(program, function, place));
            out.push_str(", elements=");
            out.push_str(&elements.to_string());
        }
    }
}

fn dump_terminator(
    program: &SsaProgram,
    function: &SsaFunction,
    terminator: &SsaTerminator,
    out: &mut String,
) {
    match terminator {
        SsaTerminator::Goto(target) => {
            out.push_str("goto ");
            out.push_str(&block_name(*target));
        }
        SsaTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            out.push_str("switch ");
            out.push_str(&operand_text(program, function, discr));
            out.push_str(" -> [0: ");
            out.push_str(&block_name(*false_target));
            out.push_str(", otherwise: ");
            out.push_str(&block_name(*true_target));
            out.push(']');
        }
        SsaTerminator::Call {
            callee,
            args,
            destination,
            target,
        } => {
            out.push_str("call ");
            out.push_str(&symbol_name(program, *callee));
            out.push('(');
            for (index, arg) in args.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&operand_text(program, function, arg));
            }
            out.push(')');
            if let Some(destination) = destination {
                out.push_str(" -> ");
                match destination {
                    SsaCallDestination::Value(value) => out.push_str(&value_name(*value)),
                    SsaCallDestination::Place(place) => {
                        out.push_str(&place_text(program, function, place));
                    }
                }
            }
            out.push_str(" then ");
            out.push_str(&block_name(*target));
        }
        SsaTerminator::Return(Some(value)) => {
            out.push_str("return ");
            out.push_str(&operand_text(program, function, value));
        }
        SsaTerminator::Return(None) => out.push_str("return"),
        SsaTerminator::Unreachable => out.push_str("unreachable"),
    }
}

fn rvalue_text(program: &SsaProgram, function: &SsaFunction, rvalue: &SsaRvalue) -> String {
    match rvalue {
        SsaRvalue::Use(operand) => operand_text(program, function, operand),
        SsaRvalue::Unary { op, arg, ty } => {
            format!(
                "{}.{} {}",
                unary_op_text(*op),
                ty.name(),
                operand_text(program, function, arg)
            )
        }
        SsaRvalue::Binary { op, lhs, rhs, ty } => {
            format!(
                "{}.{} {}, {}",
                binary_op_text(*op),
                ty.name(),
                operand_text(program, function, lhs),
                operand_text(program, function, rhs)
            )
        }
        SsaRvalue::Cast { arg, from, to } => {
            format!(
                "cast.{}.{} {}",
                from.name(),
                to.name(),
                operand_text(program, function, arg)
            )
        }
        SsaRvalue::AddressOf(place) => {
            format!("addr_of {}", place_text(program, function, place))
        }
        SsaRvalue::Load(place) => {
            format!("load {}", place_text(program, function, place))
        }
    }
}

fn operand_text(program: &SsaProgram, function: &SsaFunction, operand: &SsaOperand) -> String {
    match operand {
        SsaOperand::Const(value) => value.dump(),
        SsaOperand::Value(value) => value_name(*value),
        SsaOperand::CopyPlace(place) => format!("copy {}", place_text(program, function, place)),
        SsaOperand::MovePlace(place) => format!("move {}", place_text(program, function, place)),
    }
}

fn place_text(program: &SsaProgram, function: &SsaFunction, place: &SsaPlace) -> String {
    match place {
        SsaPlace::Local(id) => local_name(*id),
        SsaPlace::Global(symbol) => format!("@{}", symbol_name(program, *symbol)),
        SsaPlace::Deref(operand) => format!("*{}", operand_text(program, function, operand)),
        SsaPlace::Index {
            base,
            index,
            stride,
            element,
        } => {
            format!(
                "{}[{} * {}].{}",
                place_text(program, function, base),
                operand_text(program, function, index),
                stride,
                element.name()
            )
        }
    }
}

fn dump_words(symbol: &Symbol, words: &[u32], out: &mut String) {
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

fn word_text(word: u32, scalar: ScalarType) -> String {
    match scalar {
        ScalarType::I32 => ConstValue::I32(word as i32).dump(),
        ScalarType::F32 => ConstValue::F32(word).dump(),
    }
}

fn origin_text(origin: SsaValueOrigin) -> String {
    match origin {
        SsaValueOrigin::Param(index) => format!("param {index}"),
        SsaValueOrigin::InitialZero => "initial_zero".to_string(),
        SsaValueOrigin::Phi { block } => format!("phi {}", block_name(block)),
        SsaValueOrigin::Statement => "statement".to_string(),
        SsaValueOrigin::Call => "call".to_string(),
    }
}

fn symbol_name(program: &SsaProgram, id: SymbolId) -> String {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .unwrap_or_else(|| format!("<invalid:{}>", id.raw()))
}

fn value_name(id: SsaValueId) -> String {
    format!("${}", id.raw())
}

fn local_name(id: LocalId) -> String {
    format!("%{}", id.raw())
}

fn block_name(id: SsaBlockId) -> String {
    format!("bb{}", id.raw())
}

fn local_kind_text(kind: LocalKind) -> &'static str {
    match kind {
        LocalKind::Param => "param",
        LocalKind::Source => "source",
        LocalKind::Temp => "temp",
        LocalKind::ReturnSlot => "return",
    }
}

fn unary_op_text(op: MirUnaryOp) -> &'static str {
    match op {
        MirUnaryOp::Pos => "pos",
        MirUnaryOp::Neg => "neg",
        MirUnaryOp::Not => "not",
    }
}

fn binary_op_text(op: MirBinaryOp) -> &'static str {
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
