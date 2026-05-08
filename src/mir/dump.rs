use crate::hir::symbol::{Symbol, SymbolId};
use crate::hir::tree::GlobalInit;
use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::tree::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirProgram, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};

pub trait MirDump {
    fn dump_mir(&self, out: &mut String);
}

pub fn dump_mir(program: &MirProgram) -> String {
    let mut out = String::new();
    program.dump_mir(&mut out);
    out
}

impl MirDump for MirProgram {
    fn dump_mir(&self, out: &mut String) {
        out.push_str("mir module\n\n");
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

fn dump_global(program: &MirProgram, global: &MirGlobal, out: &mut String) {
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

fn dump_function(program: &MirProgram, function: &MirFunction, out: &mut String) {
    out.push_str("mir fn ");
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
    out.push_str("  locals:\n");
    for (id, local) in function.locals.iter() {
        dump_local(id, local, out);
    }
    out.push('\n');
    for (id, block) in function.blocks.iter() {
        out.push_str("  ");
        out.push_str(&block_name(id));
        out.push_str(":\n");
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

fn dump_local(id: LocalId, local: &LocalDecl, out: &mut String) {
    out.push_str("    ");
    out.push_str(&local_name(id));
    out.push_str(": ");
    if let Some(object) = &local.object {
        out.push_str(&object_text(object, local.ty.name()));
    } else {
        out.push_str(&local.ty.name());
    }
    out.push_str(" ; ");
    out.push_str(local_kind_text(local.kind));
    if let Some(name) = &local.name {
        out.push(' ');
        out.push_str(name);
    }
    out.push('\n');
}

fn dump_statement(
    program: &MirProgram,
    function: &MirFunction,
    statement: &Statement,
    out: &mut String,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            out.push_str(&place_text(program, function, place));
            out.push_str(" = ");
            out.push_str(&rvalue_text(program, function, rvalue));
        }
        Statement::Store { address, value, ty } => {
            out.push_str("store.");
            out.push_str(ty.name());
            out.push(' ');
            out.push_str(&operand_text(program, function, address));
            out.push_str(", ");
            out.push_str(&operand_text(program, function, value));
        }
        Statement::ZeroInit {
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
    program: &MirProgram,
    function: &MirFunction,
    terminator: &Terminator,
    out: &mut String,
) {
    match terminator {
        Terminator::Goto(target) => {
            out.push_str("goto ");
            out.push_str(&block_name(*target));
        }
        Terminator::SwitchBool {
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
        Terminator::Call {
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
                out.push_str(&place_text(program, function, destination));
            }
            out.push_str(" then ");
            out.push_str(&block_name(*target));
        }
        Terminator::Return(Some(value)) => {
            out.push_str("return ");
            out.push_str(&operand_text(program, function, value));
        }
        Terminator::Return(None) => out.push_str("return"),
        Terminator::Unreachable => out.push_str("unreachable"),
    }
}

fn rvalue_text(program: &MirProgram, function: &MirFunction, rvalue: &Rvalue) -> String {
    match rvalue {
        Rvalue::Use(operand) => operand_text(program, function, operand),
        Rvalue::Unary { op, arg, ty } => {
            format!(
                "{}.{} {}",
                unary_op_text(*op),
                ty.name(),
                operand_text(program, function, arg)
            )
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            format!(
                "{}.{} {}, {}",
                binary_op_text(*op),
                ty.name(),
                operand_text(program, function, lhs),
                operand_text(program, function, rhs)
            )
        }
        Rvalue::Cast { arg, from, to } => {
            format!(
                "cast.{}.{} {}",
                from.name(),
                to.name(),
                operand_text(program, function, arg)
            )
        }
        Rvalue::AddressOf(place) => {
            format!("addr_of {}", place_text(program, function, place))
        }
        Rvalue::Load(place) => {
            format!("load {}", place_text(program, function, place))
        }
    }
}

fn operand_text(program: &MirProgram, function: &MirFunction, operand: &Operand) -> String {
    match operand {
        Operand::Const(value) => value.dump(),
        Operand::Copy(place) => format!("copy {}", place_text(program, function, place)),
        Operand::Move(place) => format!("move {}", place_text(program, function, place)),
    }
}

fn place_text(program: &MirProgram, function: &MirFunction, place: &Place) -> String {
    match place {
        Place::Local(id) => local_name(*id),
        Place::Global(symbol) => format!("@{}", symbol_name(program, *symbol)),
        Place::Deref(local) => format!("*{}", local_name(*local)),
        Place::Index {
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

fn object_text(object: &MirObjectType, fallback: String) -> String {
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
    }
}

fn symbol_name(program: &MirProgram, id: SymbolId) -> String {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .unwrap_or_else(|| format!("<invalid:{}>", id.raw()))
}

fn local_name(id: LocalId) -> String {
    format!("%{}", id.raw())
}

fn block_name(id: BasicBlockId) -> String {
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
