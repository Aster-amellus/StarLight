use crate::hir::symbol::{Symbol, SymbolId, SymbolKind};
use crate::hir::tree::{
    GlobalInit, HirBinaryOp, HirBlock, HirBlockItem, HirDecl, HirExpr, HirExprKind, HirForInit,
    HirFunction, HirGlobal, HirInit, HirPlace, HirProgram, HirStmt, HirSwitchLabel, HirUnaryOp,
    HirUpdateOp, NormalizedInit,
};
use crate::hir::types::{ArrayType, ConstValue, ScalarType};

pub trait HirDump {
    fn dump_hir(&self, out: &mut String);
}

pub fn dump_hir(program: &HirProgram) -> String {
    let mut out = String::new();
    program.dump_hir(&mut out);
    out
}

impl HirDump for HirProgram {
    fn dump_hir(&self, out: &mut String) {
        out.push_str("hir module\n\n");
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

fn dump_global(program: &HirProgram, global: &HirGlobal, out: &mut String) {
    let Some(symbol) = program.symbols.get(global.symbol) else {
        out.push_str("global <invalid>\n");
        return;
    };
    let qualifier = if symbol.kind == SymbolKind::ConstScalar || symbol.is_const {
        "const"
    } else {
        "var"
    };
    out.push_str("global ");
    out.push_str(qualifier);
    out.push(' ');
    out.push_str(&symbol.name);
    out.push_str(": ");
    out.push_str(&symbol_type_text(symbol));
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

fn dump_function(program: &HirProgram, function: &HirFunction, out: &mut String) {
    let name = symbol_name(program, function.symbol);
    out.push_str("fn ");
    out.push_str(&name);
    out.push('(');
    for (index, param) in function.params.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        let Some(symbol) = program.symbols.get(param.symbol) else {
            out.push_str("<invalid>");
            continue;
        };
        out.push_str(&symbol.name);
        out.push_str(": ");
        out.push_str(&symbol_type_text(symbol));
    }
    out.push_str(") -> ");
    out.push_str(&function.ret.name());
    out.push_str(" {\n");
    dump_block_items(program, &function.body, 1, out);
    out.push_str("}\n");
}

fn dump_block_items(program: &HirProgram, block: &HirBlock, indent: usize, out: &mut String) {
    for item in &block.items {
        match item {
            HirBlockItem::Decl(decl) => dump_decl(program, decl, indent, out),
            HirBlockItem::Stmt(stmt) => dump_stmt(program, stmt, indent, out),
        }
    }
}

fn dump_decl(program: &HirProgram, decl: &HirDecl, indent: usize, out: &mut String) {
    indent_line(indent, out);
    let Some(symbol) = program.symbols.get(decl.symbol) else {
        out.push_str("let <invalid>\n");
        return;
    };
    let head = if symbol.kind == SymbolKind::ConstScalar {
        "const "
    } else {
        "let "
    };
    out.push_str(head);
    out.push_str(&symbol.name);
    out.push_str(": ");
    out.push_str(&symbol_type_text(symbol));
    if let Some(init) = &decl.init {
        out.push_str(" = ");
        match init {
            HirInit::Scalar(expr) => out.push_str(&typed_expr_text(program, expr)),
            HirInit::Aggregate(init) => dump_normalized_init(program, init, out),
        }
    }
    out.push('\n');
}

fn dump_stmt(program: &HirProgram, stmt: &HirStmt, indent: usize, out: &mut String) {
    match stmt {
        HirStmt::Block(block) => {
            indent_line(indent, out);
            out.push_str("{\n");
            dump_block_items(program, block, indent + 1, out);
            indent_line(indent, out);
            out.push_str("}\n");
        }
        HirStmt::Empty => {
            indent_line(indent, out);
            out.push_str(";\n");
        }
        HirStmt::Expr(expr) => {
            indent_line(indent, out);
            out.push_str(&typed_expr_text(program, expr));
            out.push('\n');
        }
        HirStmt::Assign { target, value } => {
            indent_line(indent, out);
            out.push_str(&place_text(program, target));
            out.push_str(" = ");
            out.push_str(&typed_expr_text(program, value));
            out.push('\n');
        }
        HirStmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            indent_line(indent, out);
            out.push_str("if ");
            out.push_str(&typed_expr_text(program, cond));
            out.push_str(" then\n");
            dump_stmt(program, then_branch, indent + 1, out);
            if let Some(else_branch) = else_branch {
                indent_line(indent, out);
                out.push_str("else\n");
                dump_stmt(program, else_branch, indent + 1, out);
            }
        }
        HirStmt::While { cond, body } => {
            indent_line(indent, out);
            out.push_str("while ");
            out.push_str(&typed_expr_text(program, cond));
            out.push('\n');
            dump_stmt(program, body, indent + 1, out);
        }
        HirStmt::For {
            init,
            cond,
            step,
            body,
        } => {
            indent_line(indent, out);
            out.push_str("for (");
            match init {
                Some(HirForInit::Decls(decls)) => {
                    out.push_str("decls ");
                    for (index, decl) in decls.iter().enumerate() {
                        if index > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&symbol_name(program, decl.symbol));
                    }
                }
                Some(HirForInit::Expr(expr)) => out.push_str(&typed_expr_text(program, expr)),
                None => {}
            }
            out.push_str("; ");
            if let Some(cond) = cond {
                out.push_str(&typed_expr_text(program, cond));
            }
            out.push_str("; ");
            if let Some(step) = step {
                out.push_str(&typed_expr_text(program, step));
            }
            out.push_str(")\n");
            dump_stmt(program, body, indent + 1, out);
        }
        HirStmt::DoWhile { body, cond } => {
            indent_line(indent, out);
            out.push_str("do\n");
            dump_stmt(program, body, indent + 1, out);
            indent_line(indent, out);
            out.push_str("while ");
            out.push_str(&typed_expr_text(program, cond));
            out.push('\n');
        }
        HirStmt::Switch {
            discr,
            prologue,
            arms,
        } => {
            indent_line(indent, out);
            out.push_str("switch ");
            out.push_str(&typed_expr_text(program, discr));
            out.push_str(" {\n");
            dump_block_items(program, prologue, indent + 1, out);
            for arm in arms {
                indent_line(indent + 1, out);
                match arm.label {
                    HirSwitchLabel::Case(value) => {
                        out.push_str("case ");
                        out.push_str(&value.to_string());
                        out.push_str(":\n");
                    }
                    HirSwitchLabel::Default => out.push_str("default:\n"),
                }
                dump_block_items(program, &arm.body, indent + 2, out);
            }
            indent_line(indent, out);
            out.push_str("}\n");
        }
        HirStmt::Break => {
            indent_line(indent, out);
            out.push_str("break\n");
        }
        HirStmt::Continue => {
            indent_line(indent, out);
            out.push_str("continue\n");
        }
        HirStmt::Return(expr) => {
            indent_line(indent, out);
            out.push_str("return");
            if let Some(expr) = expr {
                out.push(' ');
                out.push_str(&typed_expr_text(program, expr));
            }
            out.push('\n');
        }
    }
}

fn dump_normalized_init(program: &HirProgram, init: &NormalizedInit, out: &mut String) {
    out.push('[');
    for (index, element) in init.elements.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        match element {
            Some(expr) => out.push_str(&typed_expr_text(program, expr)),
            None => out.push_str("zero"),
        }
    }
    out.push(']');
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

fn dump_bytes(bytes: &[u8], out: &mut String) {
    out.push('[');
    for (index, byte) in bytes.iter().copied().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("0x{byte:02x}"));
    }
    out.push(']');
}

fn typed_expr_text(program: &HirProgram, expr: &HirExpr) -> String {
    format!("{}: {}", expr_text(program, expr), expr.ty.name())
}

fn expr_text(program: &HirProgram, expr: &HirExpr) -> String {
    match &expr.kind {
        HirExprKind::Const(value) => value.dump(),
        HirExprKind::Place(place) => place_text(program, place),
        HirExprKind::AddressOf(place) => format!("&{}", place_text(program, place)),
        HirExprKind::Call { callee, args } => {
            let args = args
                .iter()
                .map(|arg| typed_expr_text(program, arg))
                .collect::<Vec<_>>()
                .join(", ");
            format!("call {}({args})", symbol_name(program, *callee))
        }
        HirExprKind::Unary { op, expr } => {
            format!("{}{}", unary_op_text(*op), expr_text(program, expr))
        }
        HirExprKind::Binary { op, lhs, rhs } => {
            format!(
                "({} {} {})",
                typed_expr_text(program, lhs),
                binary_op_text(*op),
                typed_expr_text(program, rhs)
            )
        }
        HirExprKind::Conditional {
            cond,
            then_expr,
            else_expr,
        } => format!(
            "({} ? {} : {})",
            typed_expr_text(program, cond),
            typed_expr_text(program, then_expr),
            typed_expr_text(program, else_expr)
        ),
        HirExprKind::Assign { target, value } => format!(
            "({} = {})",
            place_text(program, target),
            typed_expr_text(program, value)
        ),
        HirExprKind::CompoundAssign {
            target, op, rhs, ..
        } => format!(
            "({} {}= {})",
            place_text(program, target),
            binary_op_text(*op),
            typed_expr_text(program, rhs)
        ),
        HirExprKind::Update { target, op, prefix } => {
            let op = match op {
                HirUpdateOp::Increment => "++",
                HirUpdateOp::Decrement => "--",
            };
            if *prefix {
                format!("{op}{}", place_text(program, target))
            } else {
                format!("{}{op}", place_text(program, target))
            }
        }
        HirExprKind::Cast { expr, to } => {
            let from = expr.ty.name();
            format!(
                "cast<{} -> {}>({})",
                from,
                to.name(),
                typed_expr_text(program, expr)
            )
        }
        HirExprKind::VectorIntrinsic { intrinsic, args } => {
            let args = args
                .iter()
                .map(|arg| typed_expr_text(program, arg))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}({args})", vector_intrinsic_text(*intrinsic))
        }
    }
}

fn vector_intrinsic_text(intrinsic: crate::hir::tree::VectorIntrinsic) -> String {
    intrinsic.source_name()
}

fn place_text(program: &HirProgram, place: &HirPlace) -> String {
    let mut text = symbol_name(program, place.base);
    for projection in &place.projections {
        match projection {
            crate::hir::tree::HirPlaceProjection::Index { index, .. } => {
                text.push('[');
                text.push_str(&typed_expr_text(program, index));
                text.push(']');
            }
            crate::hir::tree::HirPlaceProjection::Field { name, .. } => {
                text.push('.');
                text.push_str(name);
            }
            crate::hir::tree::HirPlaceProjection::DerefField { name, .. } => {
                text.push_str("->");
                text.push_str(name);
            }
        }
    }
    text
}

fn symbol_type_text(symbol: &Symbol) -> String {
    if let Some(array) = &symbol.array {
        return array_type_text(array);
    }
    symbol.ty.name()
}

fn array_type_text(array: &ArrayType) -> String {
    let dims = array
        .dims
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("][");
    format!("[{}; {dims}]", array.element.name())
}

fn word_text(word: u32, scalar: ScalarType) -> String {
    match scalar {
        ScalarType::I32 => ConstValue::I32(word as i32).dump(),
        ScalarType::F32 => ConstValue::F32(word).dump(),
        ScalarType::F64 => ConstValue::F64(u64::from(word)).dump(),
        ScalarType::CInteger(_) => ConstValue::I32(word as i32).dump(),
    }
}

fn symbol_name(program: &HirProgram, id: SymbolId) -> String {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .unwrap_or_else(|| format!("<invalid:{}>", id.raw()))
}

fn indent_line(indent: usize, out: &mut String) {
    for _ in 0..indent {
        out.push_str("  ");
    }
}

fn unary_op_text(op: HirUnaryOp) -> &'static str {
    match op {
        HirUnaryOp::Pos => "+",
        HirUnaryOp::Neg => "-",
        HirUnaryOp::Not => "!",
        HirUnaryOp::BitNot => "~",
    }
}

fn binary_op_text(op: HirBinaryOp) -> &'static str {
    match op {
        HirBinaryOp::Or => "||",
        HirBinaryOp::And => "&&",
        HirBinaryOp::BitOr => "|",
        HirBinaryOp::BitXor => "^",
        HirBinaryOp::BitAnd => "&",
        HirBinaryOp::Eq => "==",
        HirBinaryOp::Ne => "!=",
        HirBinaryOp::Lt => "<",
        HirBinaryOp::Le => "<=",
        HirBinaryOp::Gt => ">",
        HirBinaryOp::Ge => ">=",
        HirBinaryOp::Add => "+",
        HirBinaryOp::Sub => "-",
        HirBinaryOp::Shl => "<<",
        HirBinaryOp::Shr => ">>",
        HirBinaryOp::Mul => "*",
        HirBinaryOp::Div => "/",
        HirBinaryOp::Rem => "%",
    }
}
