use crate::hir::symbol::SymbolId;
use crate::hir::tree::GlobalInit;
use crate::lir::tree::{
    FrameObject, FrameObjectId, LirBlockId, LirFunction, LirGlobal, LirOperand, LirPlace,
    LirProgram, LirRvalue, LirStatement, LirTerminator, VRegDecl, VRegId,
};
use crate::mir::core::text::{
    binary_op_text, dump_bytes, dump_words, local_kind_text, object_text, unary_op_text,
};

pub trait LirDump {
    fn dump_lir(&self, out: &mut String);
}

pub fn dump_lir(program: &LirProgram) -> String {
    let mut out = String::new();
    program.dump_lir(&mut out);
    out
}

impl LirDump for LirProgram {
    fn dump_lir(&self, out: &mut String) {
        out.push_str("lir module\n\n");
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

fn dump_global(program: &LirProgram, global: &LirGlobal, out: &mut String) {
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
        GlobalInit::ConstBytes(bytes) => {
            out.push_str(" = ");
            dump_bytes(bytes, out);
        }
    }
    out.push('\n');
}

fn dump_function(program: &LirProgram, function: &LirFunction, out: &mut String) {
    out.push_str("lir fn ");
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
    dump_vregs(function, out);
    dump_frame_objects(function, out);
    out.push('\n');
    for (id, block) in function.blocks.iter() {
        out.push_str("  ");
        out.push_str(&block_name(id));
        out.push_str(" ; from ");
        out.push_str(&format!("bb{}", block.source.raw()));
        out.push_str(":\n");
        for statement in &block.statements {
            out.push_str("    ");
            dump_statement(program, statement, out);
            out.push('\n');
        }
        out.push_str("    ");
        dump_terminator(program, &block.terminator, out);
        out.push('\n');
    }
    out.push_str("}\n");
}

fn dump_vregs(function: &LirFunction, out: &mut String) {
    out.push_str("  vregs:\n");
    for (id, vreg) in function.vregs.iter() {
        out.push_str("    ");
        dump_vreg_decl(id, vreg, out);
    }
}

fn dump_frame_objects(function: &LirFunction, out: &mut String) {
    out.push_str("  frame_objects:\n");
    for (id, object) in function.frame_objects.iter() {
        out.push_str("    ");
        dump_frame_object(id, object, out);
    }
}

fn dump_vreg_decl(id: VRegId, vreg: &VRegDecl, out: &mut String) {
    out.push_str(&vreg_name(id));
    out.push_str(": ");
    out.push_str(&vreg.ty.name());
    out.push_str(" ; ");
    out.push_str(local_kind_text(vreg.kind));
    if let Some(name) = &vreg.name {
        out.push(' ');
        out.push_str(name);
    }
    out.push('\n');
}

fn dump_frame_object(id: FrameObjectId, object: &FrameObject, out: &mut String) {
    out.push_str(&frame_name(id));
    out.push_str(": ");
    if let Some(mir_object) = &object.object {
        out.push_str(&object_text(mir_object, object.ty.name()));
    } else {
        out.push_str(&object.ty.name());
    }
    out.push_str(" ; bytes=");
    out.push_str(&object.bytes.to_string());
    out.push_str(", align=");
    out.push_str(&object.align.to_string());
    out.push_str(", ");
    out.push_str(local_kind_text(object.kind));
    if let Some(name) = &object.name {
        out.push(' ');
        out.push_str(name);
    }
    out.push('\n');
}

fn dump_statement(program: &LirProgram, statement: &LirStatement, out: &mut String) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            out.push_str(&place_text(program, place));
            out.push_str(" = ");
            out.push_str(&rvalue_text(program, rvalue));
        }
        LirStatement::Store { address, value, ty } => {
            out.push_str("store.");
            out.push_str(ty.name());
            out.push(' ');
            out.push_str(&operand_text(program, address));
            out.push_str(", ");
            out.push_str(&operand_text(program, value));
        }
        LirStatement::StorePointer {
            place,
            value,
            pointee,
        } => {
            out.push_str("store_ptr.");
            out.push_str(pointee.name());
            out.push(' ');
            out.push_str(&place_text(program, place));
            out.push_str(", ");
            out.push_str(&operand_text(program, value));
        }
        LirStatement::ZeroInit {
            place,
            elements,
            element,
        } => {
            out.push_str("zero_mem.");
            out.push_str(element.name());
            out.push(' ');
            out.push_str(&place_text(program, place));
            out.push_str(", elements=");
            out.push_str(&elements.to_string());
        }
    }
}

fn dump_terminator(program: &LirProgram, terminator: &LirTerminator, out: &mut String) {
    match terminator {
        LirTerminator::Goto(target) => {
            out.push_str("jump ");
            out.push_str(&block_name(*target));
        }
        LirTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            out.push_str("branch ");
            out.push_str(&operand_text(program, discr));
            out.push_str(" -> [0: ");
            out.push_str(&block_name(*false_target));
            out.push_str(", otherwise: ");
            out.push_str(&block_name(*true_target));
            out.push(']');
        }
        LirTerminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => {
            out.push_str("switch_int ");
            out.push_str(&operand_text(program, discr));
            out.push_str(" -> [");
            for (index, case) in cases.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&case.value.to_string());
                out.push_str(": ");
                out.push_str(&block_name(case.target));
            }
            if !cases.is_empty() {
                out.push_str(", ");
            }
            out.push_str("default: ");
            out.push_str(&block_name(*default_target));
            out.push(']');
        }
        LirTerminator::Call {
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
                out.push_str(&operand_text(program, arg));
            }
            out.push(')');
            if let Some(destination) = destination {
                out.push_str(" -> ");
                out.push_str(&place_text(program, destination));
            }
            out.push_str(" then ");
            out.push_str(&block_name(*target));
        }
        LirTerminator::Return(Some(value)) => {
            out.push_str("return ");
            out.push_str(&operand_text(program, value));
        }
        LirTerminator::Return(None) => out.push_str("return"),
        LirTerminator::Unreachable => out.push_str("unreachable"),
    }
}

fn rvalue_text(program: &LirProgram, rvalue: &LirRvalue) -> String {
    match rvalue {
        LirRvalue::Use(operand) => operand_text(program, operand),
        LirRvalue::Unary { op, arg, ty } => {
            format!(
                "{}.{} {}",
                unary_op_text(*op),
                ty.name(),
                operand_text(program, arg)
            )
        }
        LirRvalue::Binary { op, lhs, rhs, ty } => {
            format!(
                "{}.{} {}, {}",
                binary_op_text(*op),
                ty.name(),
                operand_text(program, lhs),
                operand_text(program, rhs)
            )
        }
        LirRvalue::Cast { arg, from, to } => {
            format!(
                "cast.{}.{} {}",
                from.name(),
                to.name(),
                operand_text(program, arg)
            )
        }
        LirRvalue::AddressOf(place) => format!("addr {}", place_text(program, place)),
        LirRvalue::Load(place) => format!("load {}", place_text(program, place)),
        LirRvalue::LoadPointer { place, pointee } => {
            format!("load_ptr.{} {}", pointee.name(), place_text(program, place))
        }
    }
}

fn operand_text(program: &LirProgram, operand: &LirOperand) -> String {
    match operand {
        LirOperand::Const(value) => value.dump(),
        LirOperand::Copy(place) => format!("copy {}", place_text(program, place)),
        LirOperand::Move(place) => format!("move {}", place_text(program, place)),
    }
}

fn place_text(program: &LirProgram, place: &LirPlace) -> String {
    match place {
        LirPlace::VReg(id) => vreg_name(*id),
        LirPlace::FrameObject(id) => frame_name(*id),
        LirPlace::Global(symbol) => format!("@{}", symbol_name(program, *symbol)),
        LirPlace::Deref(operand) => format!("*{}", operand_text(program, operand)),
        LirPlace::Index {
            base,
            index,
            stride,
            element,
        } => {
            format!(
                "{}[{} * {}].{}",
                place_text(program, base),
                operand_text(program, index),
                stride,
                element.name()
            )
        }
        LirPlace::PointerIndex {
            base,
            index,
            stride,
            pointee,
        } => {
            format!(
                "{}[{} * {}].ptr.{}",
                place_text(program, base),
                operand_text(program, index),
                stride,
                pointee.name()
            )
        }
    }
}

fn symbol_name(program: &LirProgram, id: SymbolId) -> String {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .unwrap_or_else(|| format!("<invalid:{}>", id.raw()))
}

fn vreg_name(id: VRegId) -> String {
    format!("%v{}", id.raw())
}

fn frame_name(id: FrameObjectId) -> String {
    format!("%fo{}", id.raw())
}

fn block_name(id: LirBlockId) -> String {
    format!("lb{}", id.raw())
}
