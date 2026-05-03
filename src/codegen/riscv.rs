use std::collections::HashMap;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::frontend::ast::{
    BinaryOp, Block, BlockItem, Decl, Expr, Function, Init, Item, LValue, Program, Stmt, Type,
    UnaryOp, VarDef,
};

#[derive(Debug, Clone)]
enum Symbol {
    Const(ConstValue),
    Local {
        ty: Type,
        offset: i64,
        dims: Vec<i64>,
        by_ref: bool,
    },
    Global {
        ty: Type,
        name: String,
        dims: Vec<i64>,
    },
}

#[derive(Debug, Clone, Copy)]
enum ConstValue {
    Int(i64),
    Float(f32),
}

impl ConstValue {
    fn ty(self) -> Type {
        match self {
            Self::Int(_) => Type::Int,
            Self::Float(_) => Type::Float,
        }
    }

    fn to_int(self) -> i64 {
        match self {
            Self::Int(value) => value,
            Self::Float(value) => value as i32 as i64,
        }
    }

    fn to_float(self) -> f32 {
        match self {
            Self::Int(value) => value as f32,
            Self::Float(value) => value,
        }
    }

    fn is_true(self) -> bool {
        match self {
            Self::Int(value) => value != 0,
            Self::Float(value) => value != 0.0,
        }
    }

    fn cast_to(self, ty: Type) -> Self {
        match ty {
            Type::Int => Self::Int(self.to_int()),
            Type::Float => Self::Float(self.to_float()),
            Type::Void => self,
        }
    }

    fn to_word(self, ty: Type) -> u32 {
        match self.cast_to(ty) {
            Self::Int(value) => value as i32 as u32,
            Self::Float(value) => value.to_bits(),
        }
    }
}

#[derive(Debug, Clone)]
struct GlobalObject {
    name: String,
    values: Option<Vec<u32>>,
    bytes: i64,
}

#[derive(Debug, Clone)]
struct ParamSig {
    ty: Type,
    by_ref: bool,
}

#[derive(Debug, Clone)]
struct FunctionSig {
    ret: Type,
    params: Vec<ParamSig>,
}

#[derive(Debug)]
struct FunctionContext {
    asm: Vec<String>,
    scopes: Vec<HashMap<String, Symbol>>,
    stack_used: i64,
    label_id: usize,
    label_base: String,
    epilogue_label: String,
    return_ty: Type,
    break_labels: Vec<String>,
    continue_labels: Vec<String>,
}

impl FunctionContext {
    fn new(function_name: &str, return_ty: Type) -> Self {
        Self {
            asm: Vec::new(),
            scopes: vec![HashMap::new()],
            stack_used: 16,
            label_id: 0,
            label_base: function_name.to_string(),
            epilogue_label: format!(".L_{function_name}_epilogue"),
            return_ty,
            break_labels: Vec::new(),
            continue_labels: Vec::new(),
        }
    }

    fn line(&mut self, text: impl Into<String>) {
        self.asm.push(text.into());
    }

    fn label(&mut self, prefix: &str) -> String {
        let label = format!(".L_{}_{}_{}", self.label_base, prefix, self.label_id);
        self.label_id += 1;
        label
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn insert(&mut self, name: String, symbol: Symbol) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, symbol);
        }
    }

    fn resolve(&self, name: &str) -> Option<&Symbol> {
        self.scopes.iter().rev().find_map(|scope| scope.get(name))
    }

    fn alloc(&mut self, bytes: i64, align: i64) -> i64 {
        self.stack_used = align_to(self.stack_used, align);
        self.stack_used += align_to(bytes, align);
        -self.stack_used
    }
}

pub struct RiscvCodegen {
    options: CompileOptions,
    globals: HashMap<String, Symbol>,
    global_objects: Vec<GlobalObject>,
    functions: HashMap<String, FunctionSig>,
}

impl RiscvCodegen {
    pub fn new(options: CompileOptions) -> Self {
        Self {
            options,
            globals: HashMap::new(),
            global_objects: Vec::new(),
            functions: builtin_signatures(),
        }
    }

    pub fn emit_program(mut self, program: &Program) -> Result<String, CompileError> {
        self.collect_functions(program);
        self.collect_globals(program)?;

        let mut out = Vec::new();
        out.push("\t.option norelax".to_string());
        out.push("\t.text".to_string());
        for item in &program.items {
            if let Item::Function(function) = item {
                self.emit_function(function, &mut out)?;
            }
        }

        if !self.global_objects.is_empty() {
            out.push("\t.data".to_string());
            for global in &self.global_objects {
                out.push(format!("\t.globl {}", global.name));
                out.push(format!(
                    "\t.p2align {}",
                    if global.bytes >= 8 { 3 } else { 2 }
                ));
                out.push(format!("{}:", global.name));
                match &global.values {
                    Some(values) => {
                        for value in values {
                            out.push(format!("\t.word 0x{value:08x}"));
                        }
                    }
                    None => out.push(format!("\t.zero {}", global.bytes)),
                }
            }
        }

        let _ = self.options.optimize;
        Ok(out.join("\n") + "\n")
    }

    fn collect_functions(&mut self, program: &Program) {
        for item in &program.items {
            let Item::Function(function) = item else {
                continue;
            };
            let params = function
                .params
                .iter()
                .map(|param| ParamSig {
                    ty: param.ty,
                    by_ref: !param.dims.is_empty(),
                })
                .collect();
            self.functions.insert(
                function.name.clone(),
                FunctionSig {
                    ret: function.ret,
                    params,
                },
            );
        }
    }

    fn collect_globals(&mut self, program: &Program) -> Result<(), CompileError> {
        for item in &program.items {
            let Item::Decl(decl) = item else {
                continue;
            };
            self.collect_global_decl(decl)?;
        }
        Ok(())
    }

    fn collect_global_decl(&mut self, decl: &Decl) -> Result<(), CompileError> {
        for def in &decl.defs {
            let dims = self.eval_dims(&def.dims)?;
            if decl.is_const && dims.is_empty() {
                let value = match &def.init {
                    Some(init) => self.eval_const_init_scalar(init, decl.ty)?,
                    None => ConstValue::Int(0).cast_to(decl.ty),
                };
                self.globals.insert(def.name.clone(), Symbol::Const(value));
                continue;
            }

            let element_count = product_or_one(&dims);
            let values = match &def.init {
                Some(init) => Some(self.flatten_const_init(init, &dims, decl.ty)?),
                None => None,
            };
            let bytes = element_count * 4;
            self.globals.insert(
                def.name.clone(),
                Symbol::Global {
                    ty: decl.ty,
                    name: def.name.clone(),
                    dims: dims.clone(),
                },
            );
            self.global_objects.push(GlobalObject {
                name: def.name.clone(),
                values,
                bytes,
            });
        }
        Ok(())
    }

    fn emit_function(
        &self,
        function: &Function,
        out: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let mut cx = FunctionContext::new(&function.name, function.ret);
        for (name, symbol) in &self.globals {
            cx.insert(name.clone(), symbol.clone());
        }
        self.bind_params(function, &mut cx)?;
        self.emit_block_items(&function.body, &mut cx)?;
        cx.line(format!("{}:", cx.epilogue_label));

        let frame_size = align_to(cx.stack_used, 16);
        out.push(format!("\t.globl {}", function.name));
        out.push(format!("\t.type {}, @function", function.name));
        out.push(format!("{}:", function.name));
        emit_adjust_sp(out, -frame_size);
        emit_store_reg(out, "ra", "sp", frame_size - 8, "t6");
        emit_store_reg(out, "s0", "sp", frame_size - 16, "t6");
        emit_addi_or_li_add(out, "s0", "sp", frame_size, "t6");
        self.store_params(function, &mut cx, out)?;
        out.extend(cx.asm);
        emit_load_reg(out, "ra", "s0", -8, "t6");
        emit_load_reg(out, "s0", "s0", -16, "t6");
        emit_adjust_sp(out, frame_size);
        out.push("\tret".to_string());
        out.push(format!("\t.size {}, .-{}", function.name, function.name));
        Ok(())
    }

    fn bind_params(
        &self,
        function: &Function,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        for param in &function.params {
            let by_ref = !param.dims.is_empty();
            let dims = param
                .dims
                .iter()
                .skip(1)
                .map(|dim| match dim {
                    Some(expr) => self.eval_const_expr(expr),
                    None => Ok(0),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let offset = cx.alloc(if by_ref { 8 } else { 4 }, 8);
            cx.insert(
                param.name.clone(),
                Symbol::Local {
                    ty: param.ty,
                    offset,
                    dims,
                    by_ref,
                },
            );
        }
        Ok(())
    }

    fn store_params(
        &self,
        function: &Function,
        cx: &mut FunctionContext,
        out: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let mut int_index = 0usize;
        let mut float_index = 0usize;
        let mut int_stack_index = 0usize;
        let mut float_stack_index = 0usize;
        for param in &function.params {
            let Some(Symbol::Local { offset, .. }) = cx.resolve(&param.name) else {
                return Err(CompileError::new("internal error: missing parameter slot"));
            };
            if !param.dims.is_empty() || param.ty == Type::Int {
                if int_index < 8 {
                    emit_store_reg(out, &format!("a{int_index}"), "s0", *offset, "t6");
                } else {
                    let caller_offset = (int_stack_index * 8) as i64;
                    emit_load_reg(out, "t0", "s0", caller_offset, "t6");
                    emit_store_reg(out, "t0", "s0", *offset, "t6");
                    int_stack_index += 1;
                }
                int_index += 1;
            } else {
                if float_index < 8 {
                    emit_store_float(out, &format!("fa{float_index}"), "s0", *offset, "t6");
                } else {
                    let caller_offset = (float_stack_index * 8) as i64;
                    emit_load_float(out, "ft0", "s0", caller_offset, "t6");
                    emit_store_float(out, "ft0", "s0", *offset, "t6");
                    float_stack_index += 1;
                }
                float_index += 1;
            }
        }
        Ok(())
    }

    fn emit_block_items(
        &self,
        block: &Block,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        cx.push_scope();
        for item in &block.items {
            match item {
                BlockItem::Decl(decl) => self.emit_local_decl(decl, cx)?,
                BlockItem::Stmt(stmt) => self.emit_stmt(stmt, cx)?,
            }
        }
        cx.pop_scope();
        Ok(())
    }

    fn emit_local_decl(&self, decl: &Decl, cx: &mut FunctionContext) -> Result<(), CompileError> {
        for def in &decl.defs {
            self.emit_local_var(def, decl.is_const, decl.ty, cx)?;
        }
        Ok(())
    }

    fn emit_local_var(
        &self,
        def: &VarDef,
        is_const: bool,
        ty: Type,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        let dims = self.eval_dims_in(&def.dims, cx)?;
        if is_const && dims.is_empty() {
            let value = match &def.init {
                Some(init) => self.eval_const_init_scalar_in(init, ty, cx)?,
                None => ConstValue::Int(0).cast_to(ty),
            };
            cx.insert(def.name.clone(), Symbol::Const(value));
            return Ok(());
        }

        let bytes = product_or_one(&dims) * 4;
        let offset = cx.alloc(bytes.max(4), 8);
        cx.insert(
            def.name.clone(),
            Symbol::Local {
                ty,
                offset,
                dims: dims.clone(),
                by_ref: false,
            },
        );
        if let Some(init) = &def.init {
            self.emit_zero_local_region(offset, product_or_one(&dims), cx);
            let values = self.flatten_runtime_init(init, &dims);
            for (index, expr) in values.into_iter().enumerate() {
                let Some(expr) = expr else {
                    continue;
                };
                self.emit_addr_for_local_element(&def.name, index as i64, cx)?;
                cx.line("\taddi sp, sp, -8");
                cx.line("\tsd t0, 0(sp)");
                self.emit_expr_as(&expr, ty, cx)?;
                cx.line("\tld t1, 0(sp)");
                cx.line("\taddi sp, sp, 8");
                self.emit_store_value_to_addr(ty, "t1", cx);
            }
        }
        Ok(())
    }

    fn emit_zero_local_region(&self, offset: i64, elements: i64, cx: &mut FunctionContext) {
        if elements <= 0 {
            return;
        }
        let loop_label = cx.label("zero_init");
        let end_label = cx.label("zero_init_end");
        emit_addi_or_li_add(&mut cx.asm, "t1", "s0", offset, "t6");
        cx.line(format!("\tli t2, {elements}"));
        cx.line(format!("{loop_label}:"));
        cx.line(format!("\tbeqz t2, {end_label}"));
        cx.line("\tsw zero, 0(t1)");
        cx.line("\taddi t1, t1, 4");
        cx.line("\taddi t2, t2, -1");
        cx.line(format!("\tj {loop_label}"));
        cx.line(format!("{end_label}:"));
    }

    fn emit_stmt(&self, stmt: &Stmt, cx: &mut FunctionContext) -> Result<(), CompileError> {
        match stmt {
            Stmt::Block(block) => self.emit_block_items(block, cx),
            Stmt::Empty => Ok(()),
            Stmt::Expr(expr) => {
                self.emit_expr(expr, cx)?;
                Ok(())
            }
            Stmt::Assign { target, value } => {
                let target_ty = self.lvalue_type(target, cx)?;
                self.emit_lvalue_addr(target, cx)?;
                cx.line("\taddi sp, sp, -8");
                cx.line("\tsd t0, 0(sp)");
                self.emit_expr_as(value, target_ty, cx)?;
                cx.line("\tld t1, 0(sp)");
                cx.line("\taddi sp, sp, 8");
                self.emit_store_value_to_addr(target_ty, "t1", cx);
                Ok(())
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let else_label = cx.label("else");
                let end_label = cx.label("endif");
                self.emit_condition(cond, cx)?;
                cx.line(format!("\tbeqz t0, {else_label}"));
                self.emit_stmt(then_branch, cx)?;
                cx.line(format!("\tj {end_label}"));
                cx.line(format!("{else_label}:"));
                if let Some(else_branch) = else_branch {
                    self.emit_stmt(else_branch, cx)?;
                }
                cx.line(format!("{end_label}:"));
                Ok(())
            }
            Stmt::While { cond, body } => {
                let head = cx.label("while_head");
                let end = cx.label("while_end");
                cx.continue_labels.push(head.clone());
                cx.break_labels.push(end.clone());
                cx.line(format!("{head}:"));
                self.emit_condition(cond, cx)?;
                cx.line(format!("\tbeqz t0, {end}"));
                self.emit_stmt(body, cx)?;
                cx.line(format!("\tj {head}"));
                cx.line(format!("{end}:"));
                cx.continue_labels.pop();
                cx.break_labels.pop();
                Ok(())
            }
            Stmt::Break => {
                let Some(label) = cx.break_labels.last() else {
                    return Err(CompileError::new("break used outside loop"));
                };
                cx.line(format!("\tj {label}"));
                Ok(())
            }
            Stmt::Continue => {
                let Some(label) = cx.continue_labels.last() else {
                    return Err(CompileError::new("continue used outside loop"));
                };
                cx.line(format!("\tj {label}"));
                Ok(())
            }
            Stmt::Return(expr) => {
                if let Some(expr) = expr {
                    self.emit_expr_as(expr, cx.return_ty, cx)?;
                    match cx.return_ty {
                        Type::Int => cx.line("\tmv a0, t0"),
                        Type::Float => cx.line("\tfsgnj.s fa0, ft0, ft0"),
                        Type::Void => {}
                    }
                }
                cx.line(format!("\tj {}", cx.epilogue_label));
                Ok(())
            }
        }
    }

    fn emit_expr_as(
        &self,
        expr: &Expr,
        target_ty: Type,
        cx: &mut FunctionContext,
    ) -> Result<Type, CompileError> {
        let source_ty = self.emit_expr(expr, cx)?;
        self.convert_value(source_ty, target_ty, cx)?;
        Ok(target_ty)
    }

    fn convert_value(
        &self,
        source_ty: Type,
        target_ty: Type,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        match (source_ty, target_ty) {
            (Type::Int, Type::Float) => cx.line("\tfcvt.s.w ft0, t0"),
            (Type::Float, Type::Int) => cx.line("\tfcvt.w.s t0, ft0, rtz"),
            (_, Type::Void) => return Err(CompileError::new("cannot convert value to void")),
            _ => {}
        }
        Ok(())
    }

    fn emit_condition(&self, expr: &Expr, cx: &mut FunctionContext) -> Result<(), CompileError> {
        match self.emit_expr(expr, cx)? {
            Type::Int => cx.line("\tsnez t0, t0"),
            Type::Float => {
                cx.line("\tfcvt.s.w ft1, zero");
                cx.line("\tfeq.s t0, ft0, ft1");
                cx.line("\tseqz t0, t0");
            }
            Type::Void => return Err(CompileError::new("void expression used as condition")),
        }
        Ok(())
    }

    fn emit_store_value_to_addr(&self, ty: Type, addr: &str, cx: &mut FunctionContext) {
        match ty {
            Type::Int => cx.line(format!("\tsw t0, 0({addr})")),
            Type::Float => cx.line(format!("\tfsw ft0, 0({addr})")),
            Type::Void => {}
        }
    }

    fn emit_expr(&self, expr: &Expr, cx: &mut FunctionContext) -> Result<Type, CompileError> {
        match expr {
            Expr::Int(value) => {
                cx.line(format!("\tli t0, {value}"));
                Ok(Type::Int)
            }
            Expr::Float(value) => {
                let bits = parse_float_literal(value)?.to_bits() as i32;
                cx.line(format!("\tli t0, {bits}"));
                cx.line("\tfmv.w.x ft0, t0");
                Ok(Type::Float)
            }
            Expr::LValue(lvalue) => {
                if let Some(Symbol::Const(value)) = cx.resolve(&lvalue.name).cloned() {
                    if lvalue.indices.is_empty() {
                        match value {
                            ConstValue::Int(value) => cx.line(format!("\tli t0, {value}")),
                            ConstValue::Float(value) => {
                                cx.line(format!("\tli t0, {}", value.to_bits() as i32));
                                cx.line("\tfmv.w.x ft0, t0");
                            }
                        }
                        return Ok(value.ty());
                    }
                }
                let ty = self.lvalue_type(lvalue, cx)?;
                self.emit_lvalue_addr(lvalue, cx)?;
                match ty {
                    Type::Int => cx.line("\tlw t0, 0(t0)"),
                    Type::Float => cx.line("\tflw ft0, 0(t0)"),
                    Type::Void => {}
                }
                Ok(ty)
            }
            Expr::Call { name, args } => self.emit_call(name, args, cx),
            Expr::Unary { op, expr } => match op {
                UnaryOp::Pos => self.emit_expr(expr, cx),
                UnaryOp::Neg => {
                    let ty = self.emit_expr(expr, cx)?;
                    match ty {
                        Type::Int => cx.line("\tnegw t0, t0"),
                        Type::Float => cx.line("\tfneg.s ft0, ft0"),
                        Type::Void => return Err(CompileError::new("cannot negate void")),
                    }
                    Ok(ty)
                }
                UnaryOp::Not => {
                    self.emit_condition(expr, cx)?;
                    cx.line("\tseqz t0, t0");
                    cx.line("\tandi t0, t0, 1");
                    Ok(Type::Int)
                }
            },
            Expr::Binary { op, left, right } => self.emit_binary(*op, left, right, cx),
        }
    }

    fn emit_binary(
        &self,
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        cx: &mut FunctionContext,
    ) -> Result<Type, CompileError> {
        match op {
            BinaryOp::And => {
                let false_label = cx.label("land_false");
                let end_label = cx.label("land_end");
                self.emit_condition(left, cx)?;
                cx.line(format!("\tbeqz t0, {false_label}"));
                self.emit_condition(right, cx)?;
                cx.line(format!("\tbeqz t0, {false_label}"));
                cx.line("\tli t0, 1");
                cx.line(format!("\tj {end_label}"));
                cx.line(format!("{false_label}:"));
                cx.line("\tli t0, 0");
                cx.line(format!("{end_label}:"));
                Ok(Type::Int)
            }
            BinaryOp::Or => {
                let true_label = cx.label("lor_true");
                let end_label = cx.label("lor_end");
                self.emit_condition(left, cx)?;
                cx.line(format!("\tbnez t0, {true_label}"));
                self.emit_condition(right, cx)?;
                cx.line(format!("\tbnez t0, {true_label}"));
                cx.line("\tli t0, 0");
                cx.line(format!("\tj {end_label}"));
                cx.line(format!("{true_label}:"));
                cx.line("\tli t0, 1");
                cx.line(format!("{end_label}:"));
                Ok(Type::Int)
            }
            _ => {
                let left_ty = self.expr_type(left, cx)?;
                let right_ty = self.expr_type(right, cx)?;
                let operand_ty = if left_ty == Type::Float || right_ty == Type::Float {
                    Type::Float
                } else {
                    Type::Int
                };
                self.emit_expr_as(left, operand_ty, cx)?;
                cx.line("\taddi sp, sp, -8");
                match operand_ty {
                    Type::Int => cx.line("\tsd t0, 0(sp)"),
                    Type::Float => cx.line("\tfsw ft0, 0(sp)"),
                    Type::Void => {}
                }
                self.emit_expr_as(right, operand_ty, cx)?;
                match operand_ty {
                    Type::Int => cx.line("\tld t1, 0(sp)"),
                    Type::Float => cx.line("\tflw ft1, 0(sp)"),
                    Type::Void => {}
                }
                cx.line("\taddi sp, sp, 8");
                match op {
                    BinaryOp::Eq | BinaryOp::Ne => {
                        match operand_ty {
                            Type::Int => {
                                cx.line("\tsub t0, t1, t0");
                                if op == BinaryOp::Eq {
                                    cx.line("\tseqz t0, t0");
                                } else {
                                    cx.line("\tsnez t0, t0");
                                }
                            }
                            Type::Float => {
                                cx.line("\tfeq.s t0, ft1, ft0");
                                if op == BinaryOp::Ne {
                                    cx.line("\txori t0, t0, 1");
                                }
                            }
                            Type::Void => {}
                        }
                        Ok(Type::Int)
                    }
                    BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                        match (op, operand_ty) {
                            (BinaryOp::Lt, Type::Int) => cx.line("\tslt t0, t1, t0"),
                            (BinaryOp::Le, Type::Int) => {
                                cx.line("\tslt t0, t0, t1");
                                cx.line("\txori t0, t0, 1");
                            }
                            (BinaryOp::Gt, Type::Int) => cx.line("\tslt t0, t0, t1"),
                            (BinaryOp::Ge, Type::Int) => {
                                cx.line("\tslt t0, t1, t0");
                                cx.line("\txori t0, t0, 1");
                            }
                            (BinaryOp::Lt, Type::Float) => cx.line("\tflt.s t0, ft1, ft0"),
                            (BinaryOp::Le, Type::Float) => cx.line("\tfle.s t0, ft1, ft0"),
                            (BinaryOp::Gt, Type::Float) => cx.line("\tflt.s t0, ft0, ft1"),
                            (BinaryOp::Ge, Type::Float) => cx.line("\tfle.s t0, ft0, ft1"),
                            _ => {}
                        }
                        Ok(Type::Int)
                    }
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                        match (op, operand_ty) {
                            (BinaryOp::Add, Type::Int) => cx.line("\taddw t0, t1, t0"),
                            (BinaryOp::Sub, Type::Int) => cx.line("\tsubw t0, t1, t0"),
                            (BinaryOp::Mul, Type::Int) => cx.line("\tmulw t0, t1, t0"),
                            (BinaryOp::Div, Type::Int) => cx.line("\tdivw t0, t1, t0"),
                            (BinaryOp::Add, Type::Float) => cx.line("\tfadd.s ft0, ft1, ft0"),
                            (BinaryOp::Sub, Type::Float) => cx.line("\tfsub.s ft0, ft1, ft0"),
                            (BinaryOp::Mul, Type::Float) => cx.line("\tfmul.s ft0, ft1, ft0"),
                            (BinaryOp::Div, Type::Float) => cx.line("\tfdiv.s ft0, ft1, ft0"),
                            _ => {}
                        }
                        Ok(operand_ty)
                    }
                    BinaryOp::Rem => {
                        if operand_ty == Type::Float {
                            return Err(CompileError::new("float remainder is not supported"));
                        }
                        cx.line("\tremw t0, t1, t0");
                        Ok(Type::Int)
                    }
                    BinaryOp::And | BinaryOp::Or => Ok(Type::Int),
                }
            }
        }
    }

    fn emit_call(
        &self,
        name: &str,
        args: &[Expr],
        cx: &mut FunctionContext,
    ) -> Result<Type, CompileError> {
        let real_name = match name {
            "starttime" => "_sysy_starttime",
            "stoptime" => "_sysy_stoptime",
            _ => name,
        };
        let mut actual_args = Vec::new();
        if matches!(name, "starttime" | "stoptime") {
            actual_args.push(Expr::Int(0));
        } else {
            actual_args.extend_from_slice(args);
        }

        let sig = self.functions.get(name);
        let mut arg_tys = Vec::new();
        for (index, arg) in actual_args.iter().enumerate() {
            let param = sig.and_then(|sig| sig.params.get(index));
            if param.is_some_and(|param| param.by_ref) {
                self.emit_call_arg_ptr(arg, cx)?;
                arg_tys.push(Type::Int);
            } else {
                let target_ty = param
                    .map(|param| param.ty)
                    .unwrap_or(self.expr_type(arg, cx)?);
                self.emit_expr_as(arg, target_ty, cx)?;
                arg_tys.push(target_ty);
            }
            cx.line("\taddi sp, sp, -8");
            match arg_tys.last().copied().unwrap_or(Type::Int) {
                Type::Int => cx.line("\tsd t0, 0(sp)"),
                Type::Float => cx.line("\tfsw ft0, 0(sp)"),
                Type::Void => return Err(CompileError::new("void argument in call")),
            }
        }

        let temp_bytes = (actual_args.len() * 8) as i64;
        let stack_arg_count = stack_call_arg_count(&arg_tys);
        let call_area = align_to((stack_arg_count * 8) as i64, 16);
        let pad = (16 - ((temp_bytes + call_area) % 16)) % 16;
        if pad > 0 {
            cx.line(format!("\taddi sp, sp, -{pad}"));
        }
        if call_area > 0 {
            cx.line(format!("\taddi sp, sp, -{call_area}"));
        }

        let mut int_index = 0usize;
        let mut float_index = 0usize;
        let mut stack_index = 0usize;
        for (index, ty) in arg_tys.iter().copied().enumerate() {
            let offset = call_area + pad + ((actual_args.len() - 1 - index) * 8) as i64;
            match ty {
                Type::Int => {
                    if int_index < 8 {
                        emit_load_reg(&mut cx.asm, &format!("a{int_index}"), "sp", offset, "t6");
                    } else {
                        emit_load_reg(&mut cx.asm, "t0", "sp", offset, "t6");
                        emit_store_reg(&mut cx.asm, "t0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    int_index += 1;
                }
                Type::Float => {
                    if float_index < 8 {
                        emit_load_float(
                            &mut cx.asm,
                            &format!("fa{float_index}"),
                            "sp",
                            offset,
                            "t6",
                        );
                    } else {
                        emit_load_float(&mut cx.asm, "ft0", "sp", offset, "t6");
                        emit_store_float(&mut cx.asm, "ft0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    float_index += 1;
                }
                Type::Void => {}
            }
        }

        cx.line(format!("\tcall {real_name}"));
        let cleanup = temp_bytes + call_area + pad;
        if cleanup > 0 {
            cx.line(format!("\taddi sp, sp, {cleanup}"));
        }
        let ret = sig.map(|sig| sig.ret).unwrap_or(Type::Int);
        match ret {
            Type::Int => cx.line("\tmv t0, a0"),
            Type::Float => cx.line("\tfsgnj.s ft0, fa0, fa0"),
            Type::Void => {}
        }
        Ok(ret)
    }

    fn emit_call_arg_ptr(&self, arg: &Expr, cx: &mut FunctionContext) -> Result<(), CompileError> {
        if let Expr::LValue(lvalue) = arg {
            if self.lvalue_is_array_decay(lvalue, cx) {
                return self.emit_lvalue_addr(lvalue, cx);
            }
        }
        Err(CompileError::new("array argument must be an lvalue"))
    }

    fn lvalue_is_array_decay(&self, lvalue: &LValue, cx: &FunctionContext) -> bool {
        let Some(symbol) = cx.resolve(&lvalue.name) else {
            return false;
        };
        match symbol {
            Symbol::Local { dims, by_ref, .. } => {
                let rank = dims.len() + usize::from(*by_ref);
                rank > lvalue.indices.len()
            }
            Symbol::Global { dims, .. } => dims.len() > lvalue.indices.len(),
            Symbol::Const(_) => false,
        }
    }

    fn emit_addr_for_local_element(
        &self,
        name: &str,
        index: i64,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        let Some(Symbol::Local { offset, .. }) = cx.resolve(name).cloned() else {
            return Err(CompileError::new(
                "internal error: missing local initializer slot",
            ));
        };
        emit_addi_or_li_add(&mut cx.asm, "t0", "s0", offset + index * 4, "t6");
        Ok(())
    }

    fn lvalue_type(&self, lvalue: &LValue, cx: &FunctionContext) -> Result<Type, CompileError> {
        let symbol = cx
            .resolve(&lvalue.name)
            .ok_or_else(|| CompileError::new(format!("undefined symbol '{}'", lvalue.name)))?;
        match symbol {
            Symbol::Const(value) => Ok(value.ty()),
            Symbol::Local { ty, .. } | Symbol::Global { ty, .. } => Ok(*ty),
        }
    }

    fn emit_lvalue_addr(
        &self,
        lvalue: &LValue,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        let symbol = cx
            .resolve(&lvalue.name)
            .cloned()
            .ok_or_else(|| CompileError::new(format!("undefined symbol '{}'", lvalue.name)))?;
        match symbol {
            Symbol::Const(_) => Err(CompileError::new(format!(
                "constant '{}' does not have an address",
                lvalue.name
            ))),
            Symbol::Global { name, dims, .. } => {
                cx.line(format!("\tla t3, {name}"));
                self.emit_index_offset(&dims, false, &lvalue.indices, cx)?;
                cx.line("\tslli t4, t4, 2");
                cx.line("\tadd t0, t3, t4");
                Ok(())
            }
            Symbol::Local {
                offset,
                dims,
                by_ref,
                ..
            } => {
                if by_ref {
                    emit_load_reg(&mut cx.asm, "t3", "s0", offset, "t6");
                } else {
                    emit_addi_or_li_add(&mut cx.asm, "t3", "s0", offset, "t6");
                }
                self.emit_index_offset(&dims, by_ref, &lvalue.indices, cx)?;
                cx.line("\tslli t4, t4, 2");
                cx.line("\tadd t0, t3, t4");
                Ok(())
            }
        }
    }

    fn emit_index_offset(
        &self,
        dims: &[i64],
        by_ref: bool,
        indices: &[Expr],
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        cx.line("\tli t4, 0");
        let rank = dims.len() + usize::from(by_ref);
        if indices.len() > rank {
            return Err(CompileError::new("too many array indices"));
        }
        for (index, expr) in indices.iter().enumerate() {
            cx.line("\taddi sp, sp, -16");
            cx.line("\tsd t3, 8(sp)");
            cx.line("\tsd t4, 0(sp)");
            self.emit_expr_as(expr, Type::Int, cx)?;
            cx.line("\tld t4, 0(sp)");
            cx.line("\tld t3, 8(sp)");
            cx.line("\taddi sp, sp, 16");
            let stride = stride_for(dims, by_ref, index);
            cx.line(format!("\tli t1, {stride}"));
            cx.line("\tmul t0, t0, t1");
            cx.line("\tadd t4, t4, t0");
        }
        Ok(())
    }

    fn eval_dims(&self, dims: &[Expr]) -> Result<Vec<i64>, CompileError> {
        dims.iter().map(|expr| self.eval_const_expr(expr)).collect()
    }

    fn eval_dims_in(&self, dims: &[Expr], cx: &FunctionContext) -> Result<Vec<i64>, CompileError> {
        dims.iter()
            .map(|expr| self.eval_const_expr_in(expr, cx))
            .collect()
    }

    fn expr_type(&self, expr: &Expr, cx: &FunctionContext) -> Result<Type, CompileError> {
        match expr {
            Expr::Int(_) => Ok(Type::Int),
            Expr::Float(_) => Ok(Type::Float),
            Expr::LValue(lvalue) => self.lvalue_type(lvalue, cx),
            Expr::Call { name, .. } => Ok(self
                .functions
                .get(name)
                .map(|sig| sig.ret)
                .unwrap_or(Type::Int)),
            Expr::Unary { op, expr } => match op {
                UnaryOp::Not => Ok(Type::Int),
                UnaryOp::Pos | UnaryOp::Neg => self.expr_type(expr, cx),
            },
            Expr::Binary { op, left, right } => match op {
                BinaryOp::Or
                | BinaryOp::And
                | BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Rem => Ok(Type::Int),
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                    let lhs = self.expr_type(left, cx)?;
                    let rhs = self.expr_type(right, cx)?;
                    if lhs == Type::Float || rhs == Type::Float {
                        Ok(Type::Float)
                    } else {
                        Ok(Type::Int)
                    }
                }
            },
        }
    }

    fn eval_const_init_scalar(&self, init: &Init, ty: Type) -> Result<ConstValue, CompileError> {
        match init {
            Init::Expr(expr) => Ok(self.eval_const_value(expr)?.cast_to(ty)),
            Init::List(values) => {
                if let Some(first) = values.first() {
                    self.eval_const_init_scalar(first, ty)
                } else {
                    Ok(ConstValue::Int(0).cast_to(ty))
                }
            }
        }
    }

    fn eval_const_init_scalar_in(
        &self,
        init: &Init,
        ty: Type,
        cx: &FunctionContext,
    ) -> Result<ConstValue, CompileError> {
        match init {
            Init::Expr(expr) => Ok(self.eval_const_value_in(expr, cx)?.cast_to(ty)),
            Init::List(values) => {
                if let Some(first) = values.first() {
                    self.eval_const_init_scalar_in(first, ty, cx)
                } else {
                    Ok(ConstValue::Int(0).cast_to(ty))
                }
            }
        }
    }

    fn flatten_const_init(
        &self,
        init: &Init,
        dims: &[i64],
        ty: Type,
    ) -> Result<Vec<u32>, CompileError> {
        let count = product_or_one(dims) as usize;
        let mut values = vec![0; count];
        self.fill_const_init(init, dims, ty, &mut values, 0)?;
        Ok(values)
    }

    fn fill_const_init(
        &self,
        init: &Init,
        dims: &[i64],
        ty: Type,
        out: &mut [u32],
        start: usize,
    ) -> Result<usize, CompileError> {
        let count = product_or_one(dims) as usize;
        match init {
            Init::Expr(expr) => {
                if start < out.len() {
                    out[start] = self.eval_const_value(expr)?.to_word(ty);
                }
                Ok(1)
            }
            Init::List(values) => {
                let mut offset = 0;
                for value in values {
                    if offset >= count {
                        break;
                    }
                    match value {
                        Init::Expr(_) => {
                            offset += self.fill_const_init(value, &[], ty, out, start + offset)?;
                        }
                        Init::List(_) => {
                            let child_dims = nested_init_dims(dims);
                            let child_count = product_or_one(child_dims) as usize;
                            self.fill_const_init(value, child_dims, ty, out, start + offset)?;
                            offset += child_count;
                        }
                    }
                }
                Ok(count)
            }
        }
    }

    fn flatten_runtime_init(&self, init: &Init, dims: &[i64]) -> Vec<Option<Expr>> {
        let count = product_or_one(dims) as usize;
        let mut out = vec![None; count];
        fill_runtime_init(init, dims, &mut out, 0);
        out
    }

    fn eval_const_expr(&self, expr: &Expr) -> Result<i64, CompileError> {
        Ok(self.eval_const_value(expr)?.to_int())
    }

    fn eval_const_expr_in(&self, expr: &Expr, cx: &FunctionContext) -> Result<i64, CompileError> {
        Ok(self.eval_const_value_in(expr, cx)?.to_int())
    }

    fn eval_const_value(&self, expr: &Expr) -> Result<ConstValue, CompileError> {
        match expr {
            Expr::Int(value) => Ok(ConstValue::Int(*value)),
            Expr::Float(value) => Ok(ConstValue::Float(parse_float_literal(value)?)),
            Expr::LValue(lvalue) if lvalue.indices.is_empty() => {
                match self.globals.get(&lvalue.name) {
                    Some(Symbol::Const(value)) => Ok(*value),
                    _ => Err(CompileError::new(format!(
                        "'{}' is not a known constant",
                        lvalue.name
                    ))),
                }
            }
            Expr::Unary { op, expr } => {
                let value = self.eval_const_value(expr)?;
                Ok(match (op, value) {
                    (UnaryOp::Pos, value) => value,
                    (UnaryOp::Neg, ConstValue::Int(value)) => ConstValue::Int(-value),
                    (UnaryOp::Neg, ConstValue::Float(value)) => ConstValue::Float(-value),
                    (UnaryOp::Not, value) => ConstValue::Int(i64::from(!value.is_true())),
                })
            }
            Expr::Binary { op, left, right } => {
                let lhs = self.eval_const_value(left)?;
                let rhs = self.eval_const_value(right)?;
                eval_const_binary(*op, lhs, rhs)
            }
            Expr::LValue(_) | Expr::Call { .. } => {
                Err(CompileError::new("expression is not a constant"))
            }
        }
    }

    fn eval_const_value_in(
        &self,
        expr: &Expr,
        cx: &FunctionContext,
    ) -> Result<ConstValue, CompileError> {
        match expr {
            Expr::LValue(lvalue) if lvalue.indices.is_empty() => match cx.resolve(&lvalue.name) {
                Some(Symbol::Const(value)) => Ok(*value),
                _ => self.eval_const_value(expr),
            },
            Expr::Unary { op, expr } => {
                let value = self.eval_const_value_in(expr, cx)?;
                Ok(match (op, value) {
                    (UnaryOp::Pos, value) => value,
                    (UnaryOp::Neg, ConstValue::Int(value)) => ConstValue::Int(-value),
                    (UnaryOp::Neg, ConstValue::Float(value)) => ConstValue::Float(-value),
                    (UnaryOp::Not, value) => ConstValue::Int(i64::from(!value.is_true())),
                })
            }
            Expr::Binary { op, left, right } => {
                let lhs = self.eval_const_value_in(left, cx)?;
                let rhs = self.eval_const_value_in(right, cx)?;
                eval_const_binary(*op, lhs, rhs)
            }
            _ => self.eval_const_value(expr),
        }
    }
}

fn builtin_signatures() -> HashMap<String, FunctionSig> {
    let mut functions = HashMap::new();
    let mut insert = |name: &str, ret: Type, params: Vec<ParamSig>| {
        functions.insert(name.to_string(), FunctionSig { ret, params });
    };
    insert("getint", Type::Int, Vec::new());
    insert("getch", Type::Int, Vec::new());
    insert("getfloat", Type::Float, Vec::new());
    insert(
        "getarray",
        Type::Int,
        vec![ParamSig {
            ty: Type::Int,
            by_ref: true,
        }],
    );
    insert(
        "getfarray",
        Type::Int,
        vec![ParamSig {
            ty: Type::Float,
            by_ref: true,
        }],
    );
    insert(
        "putint",
        Type::Int,
        vec![ParamSig {
            ty: Type::Int,
            by_ref: false,
        }],
    );
    insert(
        "putch",
        Type::Int,
        vec![ParamSig {
            ty: Type::Int,
            by_ref: false,
        }],
    );
    insert(
        "putfloat",
        Type::Int,
        vec![ParamSig {
            ty: Type::Float,
            by_ref: false,
        }],
    );
    insert(
        "putarray",
        Type::Int,
        vec![
            ParamSig {
                ty: Type::Int,
                by_ref: false,
            },
            ParamSig {
                ty: Type::Int,
                by_ref: true,
            },
        ],
    );
    insert(
        "putfarray",
        Type::Int,
        vec![
            ParamSig {
                ty: Type::Int,
                by_ref: false,
            },
            ParamSig {
                ty: Type::Float,
                by_ref: true,
            },
        ],
    );
    insert(
        "starttime",
        Type::Void,
        vec![ParamSig {
            ty: Type::Int,
            by_ref: false,
        }],
    );
    insert(
        "stoptime",
        Type::Void,
        vec![ParamSig {
            ty: Type::Int,
            by_ref: false,
        }],
    );
    functions
}

fn eval_const_binary(
    op: BinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
) -> Result<ConstValue, CompileError> {
    let use_float = lhs.ty() == Type::Float || rhs.ty() == Type::Float;
    Ok(match op {
        BinaryOp::Or => ConstValue::Int(i64::from(lhs.is_true() || rhs.is_true())),
        BinaryOp::And => ConstValue::Int(i64::from(lhs.is_true() && rhs.is_true())),
        BinaryOp::Eq if use_float => ConstValue::Int(i64::from(lhs.to_float() == rhs.to_float())),
        BinaryOp::Ne if use_float => ConstValue::Int(i64::from(lhs.to_float() != rhs.to_float())),
        BinaryOp::Lt if use_float => ConstValue::Int(i64::from(lhs.to_float() < rhs.to_float())),
        BinaryOp::Le if use_float => ConstValue::Int(i64::from(lhs.to_float() <= rhs.to_float())),
        BinaryOp::Gt if use_float => ConstValue::Int(i64::from(lhs.to_float() > rhs.to_float())),
        BinaryOp::Ge if use_float => ConstValue::Int(i64::from(lhs.to_float() >= rhs.to_float())),
        BinaryOp::Add if use_float => ConstValue::Float(lhs.to_float() + rhs.to_float()),
        BinaryOp::Sub if use_float => ConstValue::Float(lhs.to_float() - rhs.to_float()),
        BinaryOp::Mul if use_float => ConstValue::Float(lhs.to_float() * rhs.to_float()),
        BinaryOp::Div if use_float => ConstValue::Float(lhs.to_float() / rhs.to_float()),
        BinaryOp::Eq => ConstValue::Int(i64::from(lhs.to_int() == rhs.to_int())),
        BinaryOp::Ne => ConstValue::Int(i64::from(lhs.to_int() != rhs.to_int())),
        BinaryOp::Lt => ConstValue::Int(i64::from(lhs.to_int() < rhs.to_int())),
        BinaryOp::Le => ConstValue::Int(i64::from(lhs.to_int() <= rhs.to_int())),
        BinaryOp::Gt => ConstValue::Int(i64::from(lhs.to_int() > rhs.to_int())),
        BinaryOp::Ge => ConstValue::Int(i64::from(lhs.to_int() >= rhs.to_int())),
        BinaryOp::Add => ConstValue::Int(lhs.to_int().wrapping_add(rhs.to_int())),
        BinaryOp::Sub => ConstValue::Int(lhs.to_int().wrapping_sub(rhs.to_int())),
        BinaryOp::Mul => ConstValue::Int(lhs.to_int().wrapping_mul(rhs.to_int())),
        BinaryOp::Div => ConstValue::Int(lhs.to_int() / rhs.to_int()),
        BinaryOp::Rem => {
            if use_float {
                return Err(CompileError::new("float remainder is not supported"));
            }
            ConstValue::Int(lhs.to_int() % rhs.to_int())
        }
    })
}

fn parse_float_literal(text: &str) -> Result<f32, CompileError> {
    let lower = text.to_ascii_lowercase();
    if lower.starts_with("0x") {
        parse_hex_float_literal(&lower)
    } else {
        text.parse::<f32>()
            .map_err(|_| CompileError::new(format!("invalid float literal '{text}'")))
    }
}

fn parse_hex_float_literal(text: &str) -> Result<f32, CompileError> {
    let rest = text
        .strip_prefix("0x")
        .ok_or_else(|| CompileError::new(format!("invalid hexadecimal float literal '{text}'")))?;
    let (significand, exponent) = rest
        .split_once('p')
        .ok_or_else(|| CompileError::new(format!("invalid hexadecimal float literal '{text}'")))?;
    let exponent = exponent
        .parse::<i32>()
        .map_err(|_| CompileError::new(format!("invalid hexadecimal float literal '{text}'")))?;
    let mut value = 0.0f64;
    let mut frac_digits = 0i32;
    let mut seen_dot = false;
    let mut seen_digit = false;
    for ch in significand.chars() {
        if ch == '.' {
            seen_dot = true;
            continue;
        }
        let digit = ch.to_digit(16).ok_or_else(|| {
            CompileError::new(format!("invalid hexadecimal float literal '{text}'"))
        })?;
        seen_digit = true;
        value = value * 16.0 + f64::from(digit);
        if seen_dot {
            frac_digits += 1;
        }
    }
    if !seen_digit {
        return Err(CompileError::new(format!(
            "invalid hexadecimal float literal '{text}'"
        )));
    }
    Ok((value * 2f64.powi(exponent - frac_digits * 4)) as f32)
}

fn stack_call_arg_count(arg_tys: &[Type]) -> usize {
    let mut int_count = 0usize;
    let mut float_count = 0usize;
    let mut stack_count = 0usize;
    for ty in arg_tys {
        match ty {
            Type::Float => {
                if float_count >= 8 {
                    stack_count += 1;
                }
                float_count += 1;
            }
            Type::Int | Type::Void => {
                if int_count >= 8 {
                    stack_count += 1;
                }
                int_count += 1;
            }
        }
    }
    stack_count
}

fn fill_runtime_init(init: &Init, dims: &[i64], out: &mut [Option<Expr>], start: usize) -> usize {
    let count = product_or_one(dims) as usize;
    match init {
        Init::Expr(expr) => {
            if start < out.len() {
                out[start] = Some(expr.clone());
            }
            1
        }
        Init::List(values) => {
            let mut offset = 0;
            for value in values {
                if offset >= count {
                    break;
                }
                match value {
                    Init::Expr(_) => offset += fill_runtime_init(value, &[], out, start + offset),
                    Init::List(_) => {
                        let child_dims = nested_init_dims(dims);
                        let child_count = product_or_one(child_dims) as usize;
                        fill_runtime_init(value, child_dims, out, start + offset);
                        offset += child_count;
                    }
                }
            }
            count
        }
    }
}

fn nested_init_dims(dims: &[i64]) -> &[i64] {
    if dims.is_empty() { dims } else { &dims[1..] }
}

fn product_or_one(dims: &[i64]) -> i64 {
    if dims.is_empty() {
        1
    } else {
        dims.iter().product()
    }
}

fn stride_for(dims: &[i64], by_ref: bool, index: usize) -> i64 {
    if by_ref {
        if index == 0 {
            return product_or_one(dims);
        }
        dims.iter().skip(index).product()
    } else {
        dims.iter().skip(index + 1).product()
    }
}

fn align_to(value: i64, align: i64) -> i64 {
    ((value + align - 1) / align) * align
}

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

fn emit_addi_or_li_add(out: &mut Vec<String>, dst: &str, base: &str, imm: i64, tmp: &str) {
    if imm == 0 {
        out.push(format!("\tmv {dst}, {base}"));
    } else if is_imm12(imm) {
        out.push(format!("\taddi {dst}, {base}, {imm}"));
    } else {
        out.push(format!("\tli {tmp}, {imm}"));
        out.push(format!("\tadd {dst}, {base}, {tmp}"));
    }
}

fn emit_store_reg(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tsd {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tsd {src}, 0({tmp})"));
    }
}

fn emit_load_reg(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tld {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tld {dst}, 0({tmp})"));
    }
}

fn emit_store_float(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tfsw {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfsw {src}, 0({tmp})"));
    }
}

fn emit_load_float(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tflw {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tflw {dst}, 0({tmp})"));
    }
}

fn emit_adjust_sp(out: &mut Vec<String>, amount: i64) {
    if amount == 0 {
        return;
    }
    if is_imm12(amount) {
        out.push(format!("\taddi sp, sp, {amount}"));
    } else if amount < 0 {
        out.push(format!("\tli t6, {}", -amount));
        out.push("\tsub sp, sp, t6".to_string());
    } else {
        out.push(format!("\tli t6, {amount}"));
        out.push("\tadd sp, sp, t6".to_string());
    }
}
