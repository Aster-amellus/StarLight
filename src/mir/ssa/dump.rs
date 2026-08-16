use std::fmt::Write;

use crate::hir::symbol::SymbolId;
use crate::hir::tree::GlobalInit;
use crate::mir::core::text::{
    binary_op_text, dump_bytes, dump_words, local_kind_text, unary_op_text,
};
use crate::mir::{LocalId, MirGlobal};

use super::tree::{
    MemoryObjectId, MirSsaBlockId, MirSsaCallDestination, MirSsaFunction, MirSsaIncoming,
    MirSsaOperand, MirSsaPhi, MirSsaPlace, MirSsaProgram, MirSsaRvalue, MirSsaStatement,
    MirSsaTerminator, MirSsaValueDecl, MirSsaValueId, MirSsaValueOrigin,
};

pub fn dump_ssa(program: &MirSsaProgram) -> String {
    let mut out = String::new();
    dump_program(program, &mut out);
    out
}

fn dump_program(program: &MirSsaProgram, out: &mut String) {
    out.push_str("ssa module\n\n");
    for global in &program.globals {
        dump_global(program, global, out);
    }
    if !program.globals.is_empty() && !program.functions.is_empty() {
        out.push('\n');
    }
    for (index, function) in program.functions.iter().enumerate() {
        dump_function(program, function, out);
        if index + 1 < program.functions.len() {
            out.push('\n');
        }
    }
}

fn dump_global(program: &MirSsaProgram, global: &MirGlobal, out: &mut String) {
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

fn dump_function(program: &MirSsaProgram, function: &MirSsaFunction, out: &mut String) {
    out.push_str("ssa fn ");
    push_symbol_name(program, function.symbol, out);
    out.push('(');
    for (index, param) in function.sig.params.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "%{}: {}", index, param.ty.name());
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
        push_block_name(id, out);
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

fn dump_value(id: MirSsaValueId, value: &MirSsaValueDecl, out: &mut String) {
    out.push_str("    ");
    push_value_name(id, out);
    out.push_str(": ");
    out.push_str(&value.ty.name());
    out.push_str(" ; ");
    out.push_str(local_kind_text(value.kind));
    if let Some(local) = value.source {
        out.push(' ');
        push_local_name(local, out);
    }
    out.push_str(" ; ");
    dump_origin(value.origin, out);
    out.push('\n');
}

fn dump_phi(phi: &MirSsaPhi, out: &mut String) {
    push_value_name(phi.dst, out);
    out.push_str(" = phi ");
    push_local_name(phi.source, out);
    out.push_str(" [");
    for (index, incoming) in phi.incomings.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        dump_incoming(*incoming, out);
    }
    out.push(']');
}

fn dump_incoming(incoming: MirSsaIncoming, out: &mut String) {
    push_block_name(incoming.block, out);
    out.push_str(": ");
    push_value_name(incoming.value, out);
}

fn dump_statement(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    statement: &MirSsaStatement,
    out: &mut String,
) {
    match statement {
        MirSsaStatement::Assign { dst, rvalue } => {
            push_value_name(*dst, out);
            out.push_str(" = ");
            dump_rvalue(program, function, rvalue, out);
        }
        MirSsaStatement::AssignPlace { place, rvalue } => {
            dump_place(program, function, place, out);
            out.push_str(" = ");
            dump_rvalue(program, function, rvalue, out);
        }
        MirSsaStatement::Store { address, value, ty } => {
            out.push_str("store.");
            out.push_str(ty.name());
            out.push(' ');
            dump_operand(program, function, address, out);
            out.push_str(", ");
            dump_operand(program, function, value, out);
        }
        MirSsaStatement::StorePointer {
            place,
            value,
            pointee,
        } => {
            out.push_str("store_ptr.");
            out.push_str(pointee.name());
            out.push(' ');
            dump_place(program, function, place, out);
            out.push_str(", ");
            dump_operand(program, function, value, out);
        }
        MirSsaStatement::ZeroInit {
            place,
            elements,
            element,
        } => {
            out.push_str("zero_init.");
            out.push_str(element.name());
            out.push(' ');
            dump_place(program, function, place, out);
            out.push_str(", elements=");
            let _ = write!(out, "{elements}");
        }
    }
}

fn dump_terminator(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    terminator: &MirSsaTerminator,
    out: &mut String,
) {
    match terminator {
        MirSsaTerminator::Goto(target) => {
            out.push_str("goto ");
            push_block_name(*target, out);
        }
        MirSsaTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            out.push_str("switch ");
            dump_operand(program, function, discr, out);
            out.push_str(" -> [0: ");
            push_block_name(*false_target, out);
            out.push_str(", otherwise: ");
            push_block_name(*true_target, out);
            out.push(']');
        }
        MirSsaTerminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => {
            out.push_str("switch_int ");
            dump_operand(program, function, discr, out);
            out.push_str(" -> [");
            for (index, case) in cases.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&case.value.to_string());
                out.push_str(": ");
                push_block_name(case.target, out);
            }
            if !cases.is_empty() {
                out.push_str(", ");
            }
            out.push_str("default: ");
            push_block_name(*default_target, out);
            out.push(']');
        }
        MirSsaTerminator::Call {
            callee,
            args,
            destination,
            target,
        } => {
            out.push_str("call ");
            push_symbol_name(program, *callee, out);
            out.push('(');
            for (index, arg) in args.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                dump_operand(program, function, arg, out);
            }
            out.push(')');
            if let Some(destination) = destination {
                out.push_str(" -> ");
                dump_call_destination(program, function, destination, out);
            }
            out.push_str(" then ");
            push_block_name(*target, out);
        }
        MirSsaTerminator::Return(Some(value)) => {
            out.push_str("return ");
            dump_operand(program, function, value, out);
        }
        MirSsaTerminator::Return(None) => out.push_str("return"),
        MirSsaTerminator::Unreachable => out.push_str("unreachable"),
    }
}

fn dump_call_destination(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    destination: &MirSsaCallDestination,
    out: &mut String,
) {
    match destination {
        MirSsaCallDestination::Value(value) => push_value_name(*value, out),
        MirSsaCallDestination::Place(place) => dump_place(program, function, place, out),
    }
}

fn dump_rvalue(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    rvalue: &MirSsaRvalue,
    out: &mut String,
) {
    match rvalue {
        MirSsaRvalue::Use(operand) => dump_operand(program, function, operand, out),
        MirSsaRvalue::Unary { op, arg, ty } => {
            out.push_str(unary_op_text(*op));
            out.push('.');
            out.push_str(ty.name());
            out.push(' ');
            dump_operand(program, function, arg, out);
        }
        MirSsaRvalue::Binary { op, lhs, rhs, ty } => {
            out.push_str(binary_op_text(*op));
            out.push('.');
            out.push_str(ty.name());
            out.push(' ');
            dump_operand(program, function, lhs, out);
            out.push_str(", ");
            dump_operand(program, function, rhs, out);
        }
        MirSsaRvalue::Cast { arg, from, to } => {
            out.push_str("cast.");
            out.push_str(from.name());
            out.push('.');
            out.push_str(to.name());
            out.push(' ');
            dump_operand(program, function, arg, out);
        }
        MirSsaRvalue::AddressOf(place) => {
            out.push_str("addr_of ");
            dump_place(program, function, place, out);
        }
        MirSsaRvalue::Load(place) => {
            out.push_str("load ");
            dump_place(program, function, place, out);
        }
        MirSsaRvalue::LoadPointer { place, pointee } => {
            out.push_str("load_ptr.");
            out.push_str(&pointee.name());
            out.push(' ');
            dump_place(program, function, place, out);
        }
    }
}

fn dump_operand(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    operand: &MirSsaOperand,
    out: &mut String,
) {
    match operand {
        MirSsaOperand::Const(value) => out.push_str(&value.dump()),
        MirSsaOperand::Value(value) => push_value_name(*value, out),
        MirSsaOperand::CopyPlace(place) => {
            out.push_str("copy ");
            dump_place(program, function, place, out);
        }
        MirSsaOperand::MovePlace(place) => {
            out.push_str("move ");
            dump_place(program, function, place, out);
        }
    }
}

fn dump_place(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    place: &MirSsaPlace,
    out: &mut String,
) {
    match place {
        MirSsaPlace::Memory(id) => push_memory_name(function, *id, out),
        MirSsaPlace::Global(symbol) => {
            out.push('@');
            push_symbol_name(program, *symbol, out);
        }
        MirSsaPlace::Deref(operand) => {
            out.push('*');
            dump_operand(program, function, operand, out);
        }
        MirSsaPlace::Index {
            base,
            index,
            stride,
            element,
        } => {
            dump_place(program, function, base, out);
            out.push('[');
            dump_operand(program, function, index, out);
            let _ = write!(out, " * {stride}].{}", element.name());
        }
        MirSsaPlace::PointerIndex {
            base,
            index,
            stride,
            pointee,
        } => {
            dump_place(program, function, base, out);
            out.push('[');
            dump_operand(program, function, index, out);
            let _ = write!(out, " * {stride}].ptr.{}", pointee.name());
        }
    }
}

fn dump_origin(origin: MirSsaValueOrigin, out: &mut String) {
    match origin {
        MirSsaValueOrigin::Param(index) => {
            let _ = write!(out, "param {index}");
        }
        MirSsaValueOrigin::InitialZero => out.push_str("initial_zero"),
        MirSsaValueOrigin::Phi { block } => {
            out.push_str("phi ");
            push_block_name(block, out);
        }
        MirSsaValueOrigin::Statement => out.push_str("statement"),
        MirSsaValueOrigin::Call => out.push_str("call"),
    }
}

fn push_symbol_name(program: &MirSsaProgram, id: SymbolId, out: &mut String) {
    if let Some(symbol) = program.symbols.get(id) {
        out.push_str(&symbol.name);
    } else {
        let _ = write!(out, "<invalid:{}>", id.raw());
    }
}

fn push_value_name(id: MirSsaValueId, out: &mut String) {
    let _ = write!(out, "${}", id.raw());
}

fn push_local_name(id: LocalId, out: &mut String) {
    let _ = write!(out, "%{}", id.raw());
}

fn push_memory_name(function: &MirSsaFunction, id: MemoryObjectId, out: &mut String) {
    if let Some(object) = function.memory_objects.get(id) {
        if let Some(name) = &object.name {
            out.push('%');
            out.push_str(name);
            return;
        }
    }
    let _ = write!(out, "%mem{}", id.raw());
}

fn push_block_name(id: MirSsaBlockId, out: &mut String) {
    let _ = write!(out, "bb{}", id.raw());
}
