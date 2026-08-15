use std::collections::BTreeSet;

use crate::error::CompileError;
use crate::frontend::ast;
use crate::hir::symbol::{
    FunctionContract, FunctionSig, ParamSig, ScopeStack, Symbol, SymbolId, SymbolKind,
    SymbolLookup, SymbolTable, empty_symbol,
};
use crate::hir::tree::{
    GlobalInit, HirBinaryOp, HirBlock, HirBlockItem, HirDecl, HirExpr, HirExprKind, HirForInit,
    HirFunction, HirGlobal, HirInit, HirParam, HirPlace, HirProgram, HirStmt, HirSwitchArm,
    HirSwitchLabel, HirUnaryOp, HirUpdateOp, NormalizedInit, PlaceType,
};
use crate::hir::types::{ArrayType, ConstValue, HirType, ScalarType, ValueType, product_or_one};

pub fn build_typed_hir(ast: &ast::Program) -> Result<HirProgram, CompileError> {
    HirBuilder::new().build(ast)
}

pub struct HirBuilder {
    symbols: SymbolTable,
    scopes: ScopeStack,
    globals: Vec<HirGlobal>,
    functions: Vec<HirFunction>,
    loop_depth: usize,
    break_depth: usize,
    return_ty: HirType,
    profile: ast::LanguageProfile,
}

impl HirBuilder {
    pub fn new() -> Self {
        Self {
            symbols: SymbolTable::new(),
            scopes: ScopeStack::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            loop_depth: 0,
            break_depth: 0,
            return_ty: HirType::Void,
            profile: ast::LanguageProfile::default(),
        }
    }

    pub fn build(mut self, program: &ast::Program) -> Result<HirProgram, CompileError> {
        self.profile = program.profile;
        self.install_runtime_functions()?;
        self.collect_global_decls(program)?;
        self.collect_function_signatures(program)?;
        self.build_function_bodies(program)?;
        Ok(HirProgram {
            symbols: self.symbols,
            globals: self.globals,
            functions: self.functions,
        })
    }

    fn install_runtime_functions(&mut self) -> Result<(), CompileError> {
        let insert = |builder: &mut Self,
                      name: &str,
                      ret: HirType,
                      params: Vec<ParamSig>|
         -> Result<SymbolId, CompileError> {
            builder.declare_symbol(SymbolSpec {
                name: name.to_string(),
                kind: SymbolKind::RuntimeFunction,
                ty: HirType::Pointer {
                    pointee: ScalarType::I32,
                },
                array: None,
                is_const: false,
                const_value: None,
                signature: Some(FunctionSig { ret, params }),
            })
        };

        for builtin in builtin_catalog(self.profile) {
            let (name, ret, params, returns_nonnegative) = builtin.signature();
            let function = insert(self, name, ret, params)?;
            if returns_nonnegative {
                self.symbols.set_function_contract(
                    function,
                    FunctionContract {
                        returns_nonnegative: true,
                    },
                );
            }
        }
        Ok(())
    }

    fn collect_function_signatures(&mut self, program: &ast::Program) -> Result<(), CompileError> {
        for item in &program.items {
            let ast::Item::Function(function) = item else {
                continue;
            };
            let sig = FunctionSig {
                ret: HirType::from_ast(function.ret),
                params: function
                    .params
                    .iter()
                    .map(|param| self.param_sig(param))
                    .collect::<Result<Vec<_>, _>>()?,
            };
            self.declare_symbol(SymbolSpec {
                name: function.name.clone(),
                kind: SymbolKind::Function,
                ty: HirType::Pointer {
                    pointee: ScalarType::I32,
                },
                array: None,
                is_const: false,
                const_value: None,
                signature: Some(sig),
            })?;
        }
        Ok(())
    }

    fn collect_global_decls(&mut self, program: &ast::Program) -> Result<(), CompileError> {
        for item in &program.items {
            let ast::Item::Decl(decl) = item else {
                continue;
            };
            self.build_global_decl(decl)?;
        }
        Ok(())
    }

    fn build_function_bodies(&mut self, program: &ast::Program) -> Result<(), CompileError> {
        for item in &program.items {
            let ast::Item::Function(function) = item else {
                continue;
            };
            let symbol = self
                .scopes
                .resolve(&function.name)
                .ok_or_else(|| CompileError::new("internal error: missing function symbol"))?;
            self.return_ty = HirType::from_ast(function.ret);
            self.scopes.push();
            let params = self.build_params(&function.params)?;
            let body = self.build_block(&function.body)?;
            self.scopes.pop();
            self.functions.push(HirFunction {
                symbol,
                ret: HirType::from_ast(function.ret),
                params,
                body,
            });
        }
        Ok(())
    }

    fn param_sig(&self, param: &ast::Param) -> Result<ParamSig, CompileError> {
        let scalar = ScalarType::from_ast(param.ty)?;
        if param.dims.is_empty() {
            Ok(ParamSig::scalar(scalar.as_hir_type()))
        } else {
            let dims = param
                .dims
                .iter()
                .skip(1)
                .map(|dim| match dim {
                    Some(expr) => self.eval_const_dim(expr),
                    None => Ok(0),
                })
                .filter_map(|result| match result {
                    Ok(0) => None,
                    other => Some(other),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ParamSig::array(scalar, dims))
        }
    }

    fn build_params(&mut self, params: &[ast::Param]) -> Result<Vec<HirParam>, CompileError> {
        let mut out = Vec::new();
        for param in params {
            let sig = self.param_sig(param)?;
            let symbol = self.declare_symbol(SymbolSpec {
                name: param.name.clone(),
                kind: SymbolKind::Param,
                ty: sig.ty,
                array: sig.array.clone(),
                is_const: false,
                const_value: None,
                signature: None,
            })?;
            out.push(HirParam { symbol });
        }
        Ok(out)
    }

    fn build_global_decl(&mut self, decl: &ast::Decl) -> Result<(), CompileError> {
        let scalar = ScalarType::from_ast(decl.ty)?;
        for def in &decl.defs {
            let dims = self.eval_dims(&def.dims)?;
            if dims.is_empty() && decl.is_const {
                let value = self.const_init_scalar(def.init.as_ref(), scalar)?;
                self.declare_symbol(SymbolSpec {
                    name: def.name.clone(),
                    kind: SymbolKind::ConstScalar,
                    ty: scalar.as_hir_type(),
                    array: None,
                    is_const: true,
                    const_value: Some(value),
                    signature: None,
                })?;
                continue;
            }

            let array = (!dims.is_empty()).then(|| ArrayType::new(scalar, dims.clone()));
            let symbol = self.declare_symbol(SymbolSpec {
                name: def.name.clone(),
                kind: SymbolKind::GlobalObject,
                ty: scalar.as_hir_type(),
                array: array.clone(),
                is_const: decl.is_const,
                const_value: None,
                signature: None,
            })?;
            let init = if dims.is_empty() {
                match &def.init {
                    Some(init) => GlobalInit::ConstWords(vec![
                        self.eval_const_init_scalar(init, scalar)?.to_word(scalar),
                    ]),
                    None => GlobalInit::Zero,
                }
            } else {
                match &def.init {
                    Some(init) => {
                        GlobalInit::ConstWords(self.flatten_const_init(init, &dims, scalar)?)
                    }
                    None => GlobalInit::Zero,
                }
            };
            self.globals.push(HirGlobal { symbol, init });
        }
        Ok(())
    }

    fn build_block(&mut self, block: &ast::Block) -> Result<HirBlock, CompileError> {
        self.scopes.push();
        let block = self.build_block_items(&block.items)?;
        self.scopes.pop();
        Ok(block)
    }

    fn build_block_items(
        &mut self,
        block_items: &[ast::BlockItem],
    ) -> Result<HirBlock, CompileError> {
        let mut items = Vec::new();
        for item in block_items {
            match item {
                ast::BlockItem::Decl(decl) => {
                    for decl in self.build_local_decl(decl)? {
                        items.push(HirBlockItem::Decl(decl));
                    }
                }
                ast::BlockItem::Stmt(stmt) => {
                    items.push(HirBlockItem::Stmt(self.build_stmt(stmt)?));
                }
            }
        }
        Ok(HirBlock { items })
    }

    fn build_local_decl(&mut self, decl: &ast::Decl) -> Result<Vec<HirDecl>, CompileError> {
        let scalar = ScalarType::from_ast(decl.ty)?;
        let mut out = Vec::new();
        for def in &decl.defs {
            let dims = self.eval_dims(&def.dims)?;
            if dims.is_empty() && decl.is_const {
                let value = self.const_init_scalar(def.init.as_ref(), scalar)?;
                let symbol = self.declare_symbol(SymbolSpec {
                    name: def.name.clone(),
                    kind: SymbolKind::ConstScalar,
                    ty: scalar.as_hir_type(),
                    array: None,
                    is_const: true,
                    const_value: Some(value),
                    signature: None,
                })?;
                out.push(HirDecl {
                    symbol,
                    init: Some(HirInit::Scalar(HirExpr::new(
                        ValueType::Scalar(scalar),
                        HirExprKind::Const(value),
                    ))),
                });
                continue;
            }

            let array = (!dims.is_empty()).then(|| ArrayType::new(scalar, dims.clone()));
            let symbol = self.declare_symbol(SymbolSpec {
                name: def.name.clone(),
                kind: SymbolKind::LocalObject,
                ty: scalar.as_hir_type(),
                array,
                is_const: decl.is_const,
                const_value: None,
                signature: None,
            })?;
            let init = match (&def.init, dims.is_empty()) {
                (Some(init), true) => Some(HirInit::Scalar(self.build_init_scalar(init, scalar)?)),
                (Some(init), false) => Some(HirInit::Aggregate(
                    self.normalize_runtime_init(init, &dims, scalar)?,
                )),
                (None, _) => None,
            };
            out.push(HirDecl { symbol, init });
        }
        Ok(out)
    }

    fn build_stmt(&mut self, stmt: &ast::Stmt) -> Result<HirStmt, CompileError> {
        match stmt {
            ast::Stmt::Block(block) => Ok(HirStmt::Block(self.build_block(block)?)),
            ast::Stmt::Empty => Ok(HirStmt::Empty),
            ast::Stmt::Expr(expr) => Ok(HirStmt::Expr(self.build_expr(expr)?)),
            ast::Stmt::Assign { target, value } => {
                let (target, target_ty) = self.build_assignment_target(target)?;
                Ok(HirStmt::Assign {
                    target,
                    value: self.build_expr_as(value, target_ty)?,
                })
            }
            ast::Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => Ok(HirStmt::If {
                cond: self.build_condition(cond)?,
                then_branch: Box::new(self.build_stmt(then_branch)?),
                else_branch: else_branch
                    .as_deref()
                    .map(|stmt| self.build_stmt(stmt).map(Box::new))
                    .transpose()?,
            }),
            ast::Stmt::While { cond, body } => {
                self.loop_depth += 1;
                self.break_depth += 1;
                let body = self.build_stmt(body)?;
                self.loop_depth -= 1;
                self.break_depth -= 1;
                Ok(HirStmt::While {
                    cond: self.build_condition(cond)?,
                    body: Box::new(body),
                })
            }
            ast::Stmt::For {
                init,
                cond,
                step,
                body,
            } => self.build_for_stmt(init.as_ref(), cond.as_ref(), step.as_ref(), body),
            ast::Stmt::DoWhile { body, cond } => {
                self.loop_depth += 1;
                self.break_depth += 1;
                let body = self.build_stmt(body)?;
                self.loop_depth -= 1;
                self.break_depth -= 1;
                Ok(HirStmt::DoWhile {
                    body: Box::new(body),
                    cond: self.build_condition(cond)?,
                })
            }
            ast::Stmt::Switch {
                discr,
                prologue,
                arms,
            } => self.build_switch_stmt(discr, prologue, arms),
            ast::Stmt::Break => {
                if self.break_depth == 0 {
                    return Err(CompileError::new("break used outside loop or switch"));
                }
                Ok(HirStmt::Break)
            }
            ast::Stmt::Continue => {
                if self.loop_depth == 0 {
                    return Err(CompileError::new("continue used outside loop"));
                }
                Ok(HirStmt::Continue)
            }
            ast::Stmt::Return(expr) => self.build_return(expr.as_ref()),
        }
    }

    fn build_for_stmt(
        &mut self,
        init: Option<&ast::ForInit>,
        cond: Option<&ast::Expr>,
        step: Option<&ast::Expr>,
        body: &ast::Stmt,
    ) -> Result<HirStmt, CompileError> {
        self.scopes.push();
        let init = match init {
            Some(ast::ForInit::Decl(decl)) => Some(HirForInit::Decls(self.build_local_decl(decl)?)),
            Some(ast::ForInit::Expr(expr)) => Some(HirForInit::Expr(self.build_expr(expr)?)),
            None => None,
        };
        let cond = cond.map(|expr| self.build_condition(expr)).transpose()?;
        let step = step.map(|expr| self.build_expr(expr)).transpose()?;
        self.loop_depth += 1;
        self.break_depth += 1;
        let body = self.build_stmt(body)?;
        self.loop_depth -= 1;
        self.break_depth -= 1;
        self.scopes.pop();
        Ok(HirStmt::For {
            init,
            cond,
            step,
            body: Box::new(body),
        })
    }

    fn build_switch_stmt(
        &mut self,
        discr: &ast::Expr,
        prologue: &[ast::BlockItem],
        arms: &[ast::SwitchArm],
    ) -> Result<HirStmt, CompileError> {
        let discr = self.build_expr(discr)?;
        if discr.ty != ValueType::Scalar(ScalarType::I32) {
            return Err(CompileError::new(
                "switch discriminant must have integer type",
            ));
        }

        self.scopes.push();
        self.break_depth += 1;
        let prologue = self.build_block_items(prologue)?;
        let mut seen_cases = BTreeSet::new();
        let mut seen_default = false;
        let mut hir_arms = Vec::with_capacity(arms.len());
        for arm in arms {
            let label = match &arm.label {
                ast::SwitchLabel::Case(expr) => {
                    let value = self.eval_const_value(expr).map_err(|error| {
                        CompileError::new(format!(
                            "case label must be an integer constant expression: {error}"
                        ))
                    })?;
                    let ConstValue::I32(value) = value else {
                        return Err(CompileError::new(
                            "case label must be an integer constant expression",
                        ));
                    };
                    if !seen_cases.insert(value) {
                        return Err(CompileError::new(format!("duplicate case value {value}")));
                    }
                    HirSwitchLabel::Case(value)
                }
                ast::SwitchLabel::Default => {
                    if seen_default {
                        return Err(CompileError::new("duplicate default label"));
                    }
                    seen_default = true;
                    HirSwitchLabel::Default
                }
            };
            hir_arms.push(HirSwitchArm {
                label,
                body: self.build_block_items(&arm.items)?,
            });
        }
        self.break_depth -= 1;
        self.scopes.pop();
        Ok(HirStmt::Switch {
            discr,
            prologue,
            arms: hir_arms,
        })
    }

    fn build_return(&mut self, expr: Option<&ast::Expr>) -> Result<HirStmt, CompileError> {
        match (self.return_ty, expr) {
            (HirType::Void, Some(_)) => Err(CompileError::new("void function cannot return value")),
            (HirType::I32, Some(expr)) => Ok(HirStmt::Return(Some(
                self.build_expr_as(expr, ScalarType::I32)?,
            ))),
            (HirType::F32, Some(expr)) => Ok(HirStmt::Return(Some(
                self.build_expr_as(expr, ScalarType::F32)?,
            ))),
            (HirType::Pointer { .. }, Some(_)) => Err(CompileError::new(
                "function cannot return pointer value in SysY",
            )),
            (_, None) => Ok(HirStmt::Return(None)),
        }
    }

    fn build_condition(&mut self, expr: &ast::Expr) -> Result<HirExpr, CompileError> {
        let expr = self.build_expr(expr)?;
        match expr.ty {
            ValueType::Scalar(_) => Ok(expr),
            ValueType::Void => Err(CompileError::new("void expression used as condition")),
            ValueType::Pointer { .. } => Err(CompileError::new(
                "array or pointer expression used as condition",
            )),
        }
    }

    fn build_expr_as(
        &mut self,
        expr: &ast::Expr,
        target: ScalarType,
    ) -> Result<HirExpr, CompileError> {
        let expr = self.build_expr(expr)?;
        self.cast_expr(expr, target)
    }

    fn build_expr(&mut self, expr: &ast::Expr) -> Result<HirExpr, CompileError> {
        match expr {
            ast::Expr::Int(value) => Ok(HirExpr::new(
                ValueType::Scalar(ScalarType::I32),
                HirExprKind::Const(ConstValue::I32(*value as i32)),
            )),
            ast::Expr::Float(value) => Ok(HirExpr::new(
                ValueType::Scalar(ScalarType::F32),
                HirExprKind::Const(ConstValue::F32(parse_float_literal(value)?.to_bits())),
            )),
            ast::Expr::LValue(lvalue) => {
                if let Some(value) = self.const_scalar_value(lvalue)? {
                    return Ok(HirExpr::new(
                        ValueType::Scalar(value.ty()),
                        HirExprKind::Const(value),
                    ));
                }
                let place = self.build_place(lvalue)?;
                Ok(HirExpr::new(
                    place.result.value_type(),
                    HirExprKind::Place(place),
                ))
            }
            ast::Expr::Call { name, args } => self.build_call(name, args),
            ast::Expr::Unary { op, expr } => self.build_unary(*op, expr),
            ast::Expr::Binary { op, left, right } => self.build_binary(*op, left, right),
            ast::Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => self.build_conditional(cond, then_expr, else_expr),
            ast::Expr::Assign { target, op, value } => {
                self.build_assignment_expr(target, *op, value)
            }
            ast::Expr::Update { target, op, prefix } => {
                self.build_update_expr(target, *op, *prefix)
            }
        }
    }

    fn build_unary(&mut self, op: ast::UnaryOp, expr: &ast::Expr) -> Result<HirExpr, CompileError> {
        let expr = self.build_expr(expr)?;
        match op {
            ast::UnaryOp::Pos | ast::UnaryOp::Neg => {
                let Some(ty) = expr.ty.scalar() else {
                    return Err(CompileError::new("unary operator requires scalar operand"));
                };
                let op = if op == ast::UnaryOp::Pos {
                    HirUnaryOp::Pos
                } else {
                    HirUnaryOp::Neg
                };
                Ok(HirExpr::new(
                    ValueType::Scalar(ty),
                    HirExprKind::Unary {
                        op,
                        expr: Box::new(expr),
                    },
                ))
            }
            ast::UnaryOp::Not => {
                if expr.ty.scalar().is_none() {
                    return Err(CompileError::new("logical not requires scalar operand"));
                }
                Ok(HirExpr::new(
                    ValueType::Scalar(ScalarType::I32),
                    HirExprKind::Unary {
                        op: HirUnaryOp::Not,
                        expr: Box::new(expr),
                    },
                ))
            }
            ast::UnaryOp::BitNot => {
                if expr.ty != ValueType::Scalar(ScalarType::I32) {
                    return Err(CompileError::new("bitwise not requires an integer operand"));
                }
                Ok(HirExpr::new(
                    ValueType::Scalar(ScalarType::I32),
                    HirExprKind::Unary {
                        op: HirUnaryOp::BitNot,
                        expr: Box::new(expr),
                    },
                ))
            }
        }
    }

    fn build_binary(
        &mut self,
        op: ast::BinaryOp,
        left: &ast::Expr,
        right: &ast::Expr,
    ) -> Result<HirExpr, CompileError> {
        if matches!(op, ast::BinaryOp::And | ast::BinaryOp::Or) {
            let lhs = self.build_condition(left)?;
            let rhs = self.build_condition(right)?;
            let op = if op == ast::BinaryOp::And {
                HirBinaryOp::And
            } else {
                HirBinaryOp::Or
            };
            return Ok(HirExpr::new(
                ValueType::Scalar(ScalarType::I32),
                HirExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            ));
        }

        let lhs = self.build_expr(left)?;
        let rhs = self.build_expr(right)?;
        let lhs_ty = lhs
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("binary operator requires scalar operands"))?;
        let rhs_ty = rhs
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("binary operator requires scalar operands"))?;
        let integer_only = matches!(
            op,
            ast::BinaryOp::BitAnd
                | ast::BinaryOp::BitOr
                | ast::BinaryOp::BitXor
                | ast::BinaryOp::Shl
                | ast::BinaryOp::Shr
        );
        if integer_only && (lhs_ty != ScalarType::I32 || rhs_ty != ScalarType::I32) {
            return Err(CompileError::new(
                "bitwise and shift operators require integer operands",
            ));
        }
        let operand_ty =
            if !integer_only && (lhs_ty == ScalarType::F32 || rhs_ty == ScalarType::F32) {
                ScalarType::F32
            } else {
                ScalarType::I32
            };
        if op == ast::BinaryOp::Rem && operand_ty == ScalarType::F32 {
            return Err(CompileError::new("float remainder is not supported"));
        }
        let lhs = self.cast_expr(lhs, operand_ty)?;
        let rhs = self.cast_expr(rhs, operand_ty)?;
        let result_ty = match op {
            ast::BinaryOp::Eq
            | ast::BinaryOp::Ne
            | ast::BinaryOp::Lt
            | ast::BinaryOp::Le
            | ast::BinaryOp::Gt
            | ast::BinaryOp::Ge
            | ast::BinaryOp::Rem
            | ast::BinaryOp::BitAnd
            | ast::BinaryOp::BitOr
            | ast::BinaryOp::BitXor
            | ast::BinaryOp::Shl
            | ast::BinaryOp::Shr => ScalarType::I32,
            ast::BinaryOp::Add | ast::BinaryOp::Sub | ast::BinaryOp::Mul | ast::BinaryOp::Div => {
                operand_ty
            }
            ast::BinaryOp::And | ast::BinaryOp::Or => ScalarType::I32,
        };
        Ok(HirExpr::new(
            ValueType::Scalar(result_ty),
            HirExprKind::Binary {
                op: map_binary_op(op),
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
        ))
    }

    fn build_conditional(
        &mut self,
        cond: &ast::Expr,
        then_expr: &ast::Expr,
        else_expr: &ast::Expr,
    ) -> Result<HirExpr, CompileError> {
        let cond = self.build_condition(cond)?;
        let then_expr = self.build_expr(then_expr)?;
        let else_expr = self.build_expr(else_expr)?;
        match (then_expr.ty, else_expr.ty) {
            (ValueType::Scalar(lhs), ValueType::Scalar(rhs)) => {
                let result_ty = if lhs == ScalarType::F32 || rhs == ScalarType::F32 {
                    ScalarType::F32
                } else {
                    ScalarType::I32
                };
                let then_expr = self.cast_expr(then_expr, result_ty)?;
                let else_expr = self.cast_expr(else_expr, result_ty)?;
                Ok(HirExpr::new(
                    ValueType::Scalar(result_ty),
                    HirExprKind::Conditional {
                        cond: Box::new(cond),
                        then_expr: Box::new(then_expr),
                        else_expr: Box::new(else_expr),
                    },
                ))
            }
            (ValueType::Void, ValueType::Void) => Ok(HirExpr::new(
                ValueType::Void,
                HirExprKind::Conditional {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                },
            )),
            _ => Err(CompileError::new(
                "conditional branches must have compatible scalar or void types",
            )),
        }
    }

    fn build_assignment_expr(
        &mut self,
        target: &ast::LValue,
        op: ast::AssignOp,
        value: &ast::Expr,
    ) -> Result<HirExpr, CompileError> {
        let (target, target_ty) = self.build_assignment_target(target)?;
        if op == ast::AssignOp::Assign {
            let value = self.build_expr_as(value, target_ty)?;
            return Ok(HirExpr::new(
                ValueType::Scalar(target_ty),
                HirExprKind::Assign {
                    target,
                    value: Box::new(value),
                },
            ));
        }

        let rhs = self.build_expr(value)?;
        let rhs_ty = rhs
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("compound assignment requires scalar operands"))?;
        let integer_only = matches!(
            op,
            ast::AssignOp::Rem
                | ast::AssignOp::BitAnd
                | ast::AssignOp::BitOr
                | ast::AssignOp::BitXor
                | ast::AssignOp::Shl
                | ast::AssignOp::Shr
        );
        if integer_only && (target_ty != ScalarType::I32 || rhs_ty != ScalarType::I32) {
            return Err(CompileError::new(
                "remainder, bitwise, and shift assignments require integer operands",
            ));
        }
        let operation_ty =
            if !integer_only && (target_ty == ScalarType::F32 || rhs_ty == ScalarType::F32) {
                ScalarType::F32
            } else {
                ScalarType::I32
            };
        let rhs = self.cast_expr(rhs, operation_ty)?;
        Ok(HirExpr::new(
            ValueType::Scalar(target_ty),
            HirExprKind::CompoundAssign {
                target,
                op: map_assign_op(op)?,
                rhs: Box::new(rhs),
                operation_ty,
            },
        ))
    }

    fn build_update_expr(
        &mut self,
        target: &ast::LValue,
        op: ast::UpdateOp,
        prefix: bool,
    ) -> Result<HirExpr, CompileError> {
        let (target, target_ty) = self.build_assignment_target(target)?;
        let op = match op {
            ast::UpdateOp::Increment => HirUpdateOp::Increment,
            ast::UpdateOp::Decrement => HirUpdateOp::Decrement,
        };
        Ok(HirExpr::new(
            ValueType::Scalar(target_ty),
            HirExprKind::Update { target, op, prefix },
        ))
    }

    fn build_call(&mut self, name: &str, args: &[ast::Expr]) -> Result<HirExpr, CompileError> {
        let callee = self
            .scopes
            .resolve(name)
            .ok_or_else(|| CompileError::new(format!("undefined function '{name}'")))?;
        let sig = self
            .symbol(callee)?
            .signature
            .clone()
            .ok_or_else(|| CompileError::new(format!("'{name}' is not callable")))?;
        let actual_args;
        let args = if matches!(name, "starttime" | "stoptime") {
            if !args.is_empty() {
                return Err(CompileError::new(format!(
                    "{name} takes no source arguments"
                )));
            }
            actual_args = vec![ast::Expr::Int(0)];
            actual_args.as_slice()
        } else {
            args
        };
        if args.len() != sig.params.len() {
            return Err(CompileError::new(format!(
                "function '{name}' expects {} arguments, got {}",
                sig.params.len(),
                args.len()
            )));
        }

        let mut hir_args = Vec::new();
        for (arg, param) in args.iter().zip(sig.params.iter()) {
            if param.is_pointer() {
                hir_args.push(self.build_pointer_arg(arg, param)?);
            } else {
                let target = param
                    .ty
                    .scalar()
                    .ok_or_else(|| CompileError::new("invalid non-scalar function parameter"))?;
                hir_args.push(self.build_expr_as(arg, target)?);
            }
        }
        Ok(HirExpr::new(
            sig.ret.value_type(),
            HirExprKind::Call {
                callee,
                args: hir_args,
            },
        ))
    }

    fn build_pointer_arg(
        &mut self,
        arg: &ast::Expr,
        param: &ParamSig,
    ) -> Result<HirExpr, CompileError> {
        let ast::Expr::LValue(lvalue) = arg else {
            return Err(CompileError::new("array argument must be an lvalue"));
        };
        let place = self.build_place(lvalue)?;
        let pointee = match param.ty {
            HirType::Pointer { pointee } => pointee,
            _ => {
                return Err(CompileError::new(
                    "internal error: expected pointer parameter",
                ));
            }
        };
        match place.result {
            PlaceType::Array(_) | PlaceType::Pointer { .. } => Ok(HirExpr::new(
                ValueType::Pointer { pointee },
                HirExprKind::Place(place),
            )),
            PlaceType::Scalar(_) => Err(CompileError::new("array argument must not be scalar")),
        }
    }

    fn cast_expr(&self, expr: HirExpr, target: ScalarType) -> Result<HirExpr, CompileError> {
        let Some(source) = expr.ty.scalar() else {
            return Err(CompileError::new("cannot cast non-scalar expression"));
        };
        if source == target {
            return Ok(expr);
        }
        Ok(HirExpr::new(
            ValueType::Scalar(target),
            HirExprKind::Cast {
                expr: Box::new(expr),
                to: target,
            },
        ))
    }

    fn build_assignment_target(
        &mut self,
        lvalue: &ast::LValue,
    ) -> Result<(HirPlace, ScalarType), CompileError> {
        let target = self.build_place(lvalue)?;
        let target_ty = match target.result {
            PlaceType::Scalar(ty) => ty,
            PlaceType::Array(_) | PlaceType::Pointer { .. } => {
                return Err(CompileError::new("assignment target must be a scalar"));
            }
        };
        let symbol = self.symbol(target.base)?;
        if symbol.kind == SymbolKind::ConstScalar || symbol.is_const {
            return Err(CompileError::new(format!(
                "cannot assign to constant '{}'",
                symbol.name
            )));
        }
        Ok((target, target_ty))
    }

    fn build_place(&mut self, lvalue: &ast::LValue) -> Result<HirPlace, CompileError> {
        let id = self
            .scopes
            .resolve(&lvalue.name)
            .ok_or_else(|| CompileError::new(format!("undefined symbol '{}'", lvalue.name)))?;
        let symbol = self.symbol(id)?.clone();
        if symbol.kind == SymbolKind::Function || symbol.kind == SymbolKind::RuntimeFunction {
            return Err(CompileError::new(format!(
                "function '{}' cannot be used as a value",
                symbol.name
            )));
        }
        let mut indices = Vec::new();
        for index in &lvalue.indices {
            indices.push(self.build_expr_as(index, ScalarType::I32)?);
        }
        let result = self.place_result_type(&symbol, indices.len())?;
        Ok(HirPlace {
            base: id,
            indices,
            result,
        })
    }

    fn place_result_type(
        &self,
        symbol: &Symbol,
        index_count: usize,
    ) -> Result<PlaceType, CompileError> {
        if let HirType::Pointer { pointee } = symbol.ty {
            let dims = symbol
                .array
                .as_ref()
                .map(|array| array.dims.as_slice())
                .unwrap_or(&[]);
            let rank = dims.len() + 1;
            if index_count > rank {
                return Err(CompileError::new("too many array indices"));
            }
            if index_count == rank {
                return Ok(PlaceType::Scalar(pointee));
            }
            let remaining = if index_count == 0 {
                dims.to_vec()
            } else {
                dims.iter()
                    .skip(index_count.saturating_sub(1))
                    .copied()
                    .collect()
            };
            return Ok(PlaceType::Pointer {
                pointee,
                dims: remaining,
            });
        }
        if let Some(array) = &symbol.array {
            if index_count > array.dims.len() {
                return Err(CompileError::new("too many array indices"));
            }
            if index_count == array.dims.len() {
                return Ok(PlaceType::Scalar(array.element));
            }
            return Ok(PlaceType::Array(ArrayType::new(
                array.element,
                array.dims[index_count..].to_vec(),
            )));
        }
        if index_count > 0 {
            return Err(CompileError::new("scalar value indexed as array"));
        }
        let Some(scalar) = symbol.ty.scalar() else {
            return Err(CompileError::new("symbol does not name a scalar value"));
        };
        Ok(PlaceType::Scalar(scalar))
    }

    fn const_scalar_value(&self, lvalue: &ast::LValue) -> Result<Option<ConstValue>, CompileError> {
        if !lvalue.indices.is_empty() {
            return Ok(None);
        }
        let Some(id) = self.scopes.resolve(&lvalue.name) else {
            return Ok(None);
        };
        Ok(self.symbol(id)?.const_value)
    }

    fn declare_symbol(&mut self, spec: SymbolSpec) -> Result<SymbolId, CompileError> {
        if self.scopes.contains_current(&spec.name) {
            return Err(CompileError::new(format!(
                "duplicate definition of '{}'",
                spec.name
            )));
        }
        let mut symbol = empty_symbol(spec.name.clone(), spec.kind, spec.ty);
        symbol.array = spec.array;
        symbol.is_const = spec.is_const;
        symbol.const_value = spec.const_value;
        symbol.signature = spec.signature;
        let id = self.symbols.alloc(symbol);
        self.scopes.insert(spec.name, id)?;
        Ok(id)
    }

    fn symbol(&self, id: SymbolId) -> Result<&Symbol, CompileError> {
        self.symbols
            .get(id)
            .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
    }

    fn eval_dims(&self, dims: &[ast::Expr]) -> Result<Vec<usize>, CompileError> {
        dims.iter().map(|expr| self.eval_const_dim(expr)).collect()
    }

    fn eval_const_dim(&self, expr: &ast::Expr) -> Result<usize, CompileError> {
        let value = self.eval_const_value(expr)?.to_i32();
        if value <= 0 {
            return Err(CompileError::new("array dimension must be positive"));
        }
        Ok(value as usize)
    }

    fn const_init_scalar(
        &self,
        init: Option<&ast::Init>,
        ty: ScalarType,
    ) -> Result<ConstValue, CompileError> {
        match init {
            Some(init) => Ok(self.eval_const_init_scalar(init, ty)?.cast_to(ty)),
            None => Ok(ConstValue::zero(ty)),
        }
    }

    fn eval_const_init_scalar(
        &self,
        init: &ast::Init,
        ty: ScalarType,
    ) -> Result<ConstValue, CompileError> {
        match init {
            ast::Init::Expr(expr) => Ok(self.eval_const_value(expr)?.cast_to(ty)),
            ast::Init::List(values) => {
                if let Some(first) = values.first() {
                    self.eval_const_init_scalar(first, ty)
                } else {
                    Ok(ConstValue::zero(ty))
                }
            }
        }
    }

    fn build_init_scalar(
        &mut self,
        init: &ast::Init,
        ty: ScalarType,
    ) -> Result<HirExpr, CompileError> {
        match init {
            ast::Init::Expr(expr) => self.build_expr_as(expr, ty),
            ast::Init::List(values) => {
                if let Some(first) = values.first() {
                    self.build_init_scalar(first, ty)
                } else {
                    Ok(HirExpr::new(
                        ValueType::Scalar(ty),
                        HirExprKind::Const(ConstValue::zero(ty)),
                    ))
                }
            }
        }
    }

    fn normalize_runtime_init(
        &mut self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
    ) -> Result<NormalizedInit, CompileError> {
        let mut elements = vec![None; product_or_one(dims)];
        self.fill_runtime_init(init, dims, ty, &mut elements, 0)?;
        Ok(NormalizedInit {
            element: ty,
            dims: dims.to_vec(),
            elements,
        })
    }

    fn fill_runtime_init(
        &mut self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
        out: &mut [Option<HirExpr>],
        start: usize,
    ) -> Result<usize, CompileError> {
        let count = product_or_one(dims);
        match init {
            ast::Init::Expr(expr) => {
                if start < out.len() {
                    out[start] = Some(self.build_expr_as(expr, ty)?);
                }
                Ok(1)
            }
            ast::Init::List(values) => {
                let mut offset = 0;
                for value in values {
                    if offset >= count {
                        break;
                    }
                    match value {
                        ast::Init::Expr(_) => {
                            offset +=
                                self.fill_runtime_init(value, &[], ty, out, start + offset)?;
                        }
                        ast::Init::List(_) => {
                            let child_dims = nested_init_dims(dims);
                            let child_count = product_or_one(child_dims);
                            self.fill_runtime_init(value, child_dims, ty, out, start + offset)?;
                            offset += child_count;
                        }
                    }
                }
                Ok(count)
            }
        }
    }

    fn flatten_const_init(
        &self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
    ) -> Result<Vec<u32>, CompileError> {
        let mut values = vec![0; product_or_one(dims)];
        self.fill_const_init(init, dims, ty, &mut values, 0)?;
        Ok(values)
    }

    fn fill_const_init(
        &self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
        out: &mut [u32],
        start: usize,
    ) -> Result<usize, CompileError> {
        let count = product_or_one(dims);
        match init {
            ast::Init::Expr(expr) => {
                if start < out.len() {
                    out[start] = self.eval_const_value(expr)?.to_word(ty);
                }
                Ok(1)
            }
            ast::Init::List(values) => {
                let mut offset = 0;
                for value in values {
                    if offset >= count {
                        break;
                    }
                    match value {
                        ast::Init::Expr(_) => {
                            offset += self.fill_const_init(value, &[], ty, out, start + offset)?;
                        }
                        ast::Init::List(_) => {
                            let child_dims = nested_init_dims(dims);
                            let child_count = product_or_one(child_dims);
                            self.fill_const_init(value, child_dims, ty, out, start + offset)?;
                            offset += child_count;
                        }
                    }
                }
                Ok(count)
            }
        }
    }

    fn eval_const_value(&self, expr: &ast::Expr) -> Result<ConstValue, CompileError> {
        match expr {
            ast::Expr::Int(value) => Ok(ConstValue::I32(*value as i32)),
            ast::Expr::Float(value) => Ok(ConstValue::F32(parse_float_literal(value)?.to_bits())),
            ast::Expr::LValue(lvalue) if lvalue.indices.is_empty() => {
                let Some(id) = self.scopes.resolve(&lvalue.name) else {
                    return Err(CompileError::new(format!(
                        "'{}' is not a known constant",
                        lvalue.name
                    )));
                };
                self.symbol(id)?.const_value.ok_or_else(|| {
                    CompileError::new(format!("'{}' is not a known constant", lvalue.name))
                })
            }
            ast::Expr::Unary { op, expr } => {
                let value = self.eval_const_value(expr)?;
                Ok(match (op, value) {
                    (ast::UnaryOp::Pos, value) => value,
                    (ast::UnaryOp::Neg, ConstValue::I32(value)) => {
                        ConstValue::I32(value.wrapping_neg())
                    }
                    (ast::UnaryOp::Neg, ConstValue::F32(bits)) => {
                        ConstValue::F32((-f32::from_bits(bits)).to_bits())
                    }
                    (ast::UnaryOp::Not, value) => ConstValue::I32(i32::from(!value.is_true())),
                    (ast::UnaryOp::BitNot, ConstValue::I32(value)) => ConstValue::I32(!value),
                    (ast::UnaryOp::BitNot, ConstValue::F32(_)) => {
                        return Err(CompileError::new(
                            "bitwise not requires an integer constant",
                        ));
                    }
                })
            }
            ast::Expr::Binary {
                op: ast::BinaryOp::And,
                left,
                right,
            } => {
                let lhs = self.eval_const_value(left)?;
                if !lhs.is_true() {
                    Ok(ConstValue::I32(0))
                } else {
                    Ok(ConstValue::I32(i32::from(
                        self.eval_const_value(right)?.is_true(),
                    )))
                }
            }
            ast::Expr::Binary {
                op: ast::BinaryOp::Or,
                left,
                right,
            } => {
                let lhs = self.eval_const_value(left)?;
                if lhs.is_true() {
                    Ok(ConstValue::I32(1))
                } else {
                    Ok(ConstValue::I32(i32::from(
                        self.eval_const_value(right)?.is_true(),
                    )))
                }
            }
            ast::Expr::Binary { op, left, right } => {
                let lhs = self.eval_const_value(left)?;
                let rhs = self.eval_const_value(right)?;
                eval_const_binary(*op, lhs, rhs)
            }
            ast::Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                if self.eval_const_value(cond)?.is_true() {
                    self.eval_const_value(then_expr)
                } else {
                    self.eval_const_value(else_expr)
                }
            }
            ast::Expr::LValue(_)
            | ast::Expr::Call { .. }
            | ast::Expr::Assign { .. }
            | ast::Expr::Update { .. } => Err(CompileError::new("expression is not a constant")),
        }
    }
}

impl Default for HirBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
enum RuntimeBuiltin {
    GetInt,
    GetCh,
    GetFloat,
    GetArray,
    GetFArray,
    PutInt,
    PutCh,
    PutFloat,
    PutArray,
    PutFArray,
    StartTime,
    StopTime,
}

const SYSY2022_BUILTINS: &[RuntimeBuiltin] = &[
    RuntimeBuiltin::GetInt,
    RuntimeBuiltin::GetCh,
    RuntimeBuiltin::GetFloat,
    RuntimeBuiltin::GetArray,
    RuntimeBuiltin::GetFArray,
    RuntimeBuiltin::PutInt,
    RuntimeBuiltin::PutCh,
    RuntimeBuiltin::PutFloat,
    RuntimeBuiltin::PutArray,
    RuntimeBuiltin::PutFArray,
    RuntimeBuiltin::StartTime,
    RuntimeBuiltin::StopTime,
];

// CommonC is a source-language profile for the same SysY runtime target. Keep
// its catalog separate so either profile can evolve without silently changing
// the other profile's source-visible runtime ABI.
const COMMON_C_BUILTINS: &[RuntimeBuiltin] = &[
    RuntimeBuiltin::GetInt,
    RuntimeBuiltin::GetCh,
    RuntimeBuiltin::GetFloat,
    RuntimeBuiltin::GetArray,
    RuntimeBuiltin::GetFArray,
    RuntimeBuiltin::PutInt,
    RuntimeBuiltin::PutCh,
    RuntimeBuiltin::PutFloat,
    RuntimeBuiltin::PutArray,
    RuntimeBuiltin::PutFArray,
    RuntimeBuiltin::StartTime,
    RuntimeBuiltin::StopTime,
];

fn builtin_catalog(profile: ast::LanguageProfile) -> &'static [RuntimeBuiltin] {
    match profile {
        ast::LanguageProfile::SysY2022 => SYSY2022_BUILTINS,
        ast::LanguageProfile::CommonC => COMMON_C_BUILTINS,
    }
}

impl RuntimeBuiltin {
    fn signature(self) -> (&'static str, HirType, Vec<ParamSig>, bool) {
        match self {
            Self::GetInt => ("getint", HirType::I32, Vec::new(), false),
            Self::GetCh => ("getch", HirType::I32, Vec::new(), false),
            Self::GetFloat => ("getfloat", HirType::F32, Vec::new(), false),
            Self::GetArray => (
                "getarray",
                HirType::I32,
                vec![ParamSig::array(ScalarType::I32, Vec::new())],
                true,
            ),
            Self::GetFArray => (
                "getfarray",
                HirType::I32,
                vec![ParamSig::array(ScalarType::F32, Vec::new())],
                true,
            ),
            Self::PutInt => (
                "putint",
                HirType::I32,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
            Self::PutCh => (
                "putch",
                HirType::I32,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
            Self::PutFloat => (
                "putfloat",
                HirType::I32,
                vec![ParamSig::scalar(HirType::F32)],
                false,
            ),
            Self::PutArray => (
                "putarray",
                HirType::I32,
                vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::array(ScalarType::I32, Vec::new()),
                ],
                false,
            ),
            Self::PutFArray => (
                "putfarray",
                HirType::I32,
                vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::array(ScalarType::F32, Vec::new()),
                ],
                false,
            ),
            Self::StartTime => (
                "starttime",
                HirType::Void,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
            Self::StopTime => (
                "stoptime",
                HirType::Void,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
        }
    }
}

struct SymbolSpec {
    name: String,
    kind: SymbolKind,
    ty: HirType,
    array: Option<ArrayType>,
    is_const: bool,
    const_value: Option<ConstValue>,
    signature: Option<FunctionSig>,
}

fn nested_init_dims(dims: &[usize]) -> &[usize] {
    if dims.is_empty() { dims } else { &dims[1..] }
}

fn map_binary_op(op: ast::BinaryOp) -> HirBinaryOp {
    match op {
        ast::BinaryOp::Or => HirBinaryOp::Or,
        ast::BinaryOp::And => HirBinaryOp::And,
        ast::BinaryOp::BitOr => HirBinaryOp::BitOr,
        ast::BinaryOp::BitXor => HirBinaryOp::BitXor,
        ast::BinaryOp::BitAnd => HirBinaryOp::BitAnd,
        ast::BinaryOp::Eq => HirBinaryOp::Eq,
        ast::BinaryOp::Ne => HirBinaryOp::Ne,
        ast::BinaryOp::Lt => HirBinaryOp::Lt,
        ast::BinaryOp::Le => HirBinaryOp::Le,
        ast::BinaryOp::Gt => HirBinaryOp::Gt,
        ast::BinaryOp::Ge => HirBinaryOp::Ge,
        ast::BinaryOp::Add => HirBinaryOp::Add,
        ast::BinaryOp::Sub => HirBinaryOp::Sub,
        ast::BinaryOp::Shl => HirBinaryOp::Shl,
        ast::BinaryOp::Shr => HirBinaryOp::Shr,
        ast::BinaryOp::Mul => HirBinaryOp::Mul,
        ast::BinaryOp::Div => HirBinaryOp::Div,
        ast::BinaryOp::Rem => HirBinaryOp::Rem,
    }
}

fn map_assign_op(op: ast::AssignOp) -> Result<HirBinaryOp, CompileError> {
    match op {
        ast::AssignOp::Assign => Err(CompileError::new(
            "internal error: plain assignment has no binary operator",
        )),
        ast::AssignOp::Add => Ok(HirBinaryOp::Add),
        ast::AssignOp::Sub => Ok(HirBinaryOp::Sub),
        ast::AssignOp::Mul => Ok(HirBinaryOp::Mul),
        ast::AssignOp::Div => Ok(HirBinaryOp::Div),
        ast::AssignOp::Rem => Ok(HirBinaryOp::Rem),
        ast::AssignOp::BitAnd => Ok(HirBinaryOp::BitAnd),
        ast::AssignOp::BitOr => Ok(HirBinaryOp::BitOr),
        ast::AssignOp::BitXor => Ok(HirBinaryOp::BitXor),
        ast::AssignOp::Shl => Ok(HirBinaryOp::Shl),
        ast::AssignOp::Shr => Ok(HirBinaryOp::Shr),
    }
}

fn eval_const_binary(
    op: ast::BinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
) -> Result<ConstValue, CompileError> {
    let use_float = lhs.ty() == ScalarType::F32 || rhs.ty() == ScalarType::F32;
    Ok(match op {
        ast::BinaryOp::Or => ConstValue::I32(i32::from(lhs.is_true() || rhs.is_true())),
        ast::BinaryOp::And => ConstValue::I32(i32::from(lhs.is_true() && rhs.is_true())),
        ast::BinaryOp::BitOr
        | ast::BinaryOp::BitXor
        | ast::BinaryOp::BitAnd
        | ast::BinaryOp::Shl
        | ast::BinaryOp::Shr
            if use_float =>
        {
            return Err(CompileError::new(
                "bitwise and shift operators require integer constants",
            ));
        }
        ast::BinaryOp::Eq if use_float => ConstValue::I32(i32::from(lhs.to_f32() == rhs.to_f32())),
        ast::BinaryOp::Ne if use_float => ConstValue::I32(i32::from(lhs.to_f32() != rhs.to_f32())),
        ast::BinaryOp::Lt if use_float => ConstValue::I32(i32::from(lhs.to_f32() < rhs.to_f32())),
        ast::BinaryOp::Le if use_float => ConstValue::I32(i32::from(lhs.to_f32() <= rhs.to_f32())),
        ast::BinaryOp::Gt if use_float => ConstValue::I32(i32::from(lhs.to_f32() > rhs.to_f32())),
        ast::BinaryOp::Ge if use_float => ConstValue::I32(i32::from(lhs.to_f32() >= rhs.to_f32())),
        ast::BinaryOp::Add if use_float => ConstValue::F32((lhs.to_f32() + rhs.to_f32()).to_bits()),
        ast::BinaryOp::Sub if use_float => ConstValue::F32((lhs.to_f32() - rhs.to_f32()).to_bits()),
        ast::BinaryOp::Mul if use_float => ConstValue::F32((lhs.to_f32() * rhs.to_f32()).to_bits()),
        ast::BinaryOp::Div if use_float => ConstValue::F32((lhs.to_f32() / rhs.to_f32()).to_bits()),
        ast::BinaryOp::Eq => ConstValue::I32(i32::from(lhs.to_i32() == rhs.to_i32())),
        ast::BinaryOp::Ne => ConstValue::I32(i32::from(lhs.to_i32() != rhs.to_i32())),
        ast::BinaryOp::Lt => ConstValue::I32(i32::from(lhs.to_i32() < rhs.to_i32())),
        ast::BinaryOp::Le => ConstValue::I32(i32::from(lhs.to_i32() <= rhs.to_i32())),
        ast::BinaryOp::Gt => ConstValue::I32(i32::from(lhs.to_i32() > rhs.to_i32())),
        ast::BinaryOp::Ge => ConstValue::I32(i32::from(lhs.to_i32() >= rhs.to_i32())),
        ast::BinaryOp::Add => ConstValue::I32(lhs.to_i32().wrapping_add(rhs.to_i32())),
        ast::BinaryOp::Sub => ConstValue::I32(lhs.to_i32().wrapping_sub(rhs.to_i32())),
        ast::BinaryOp::Mul => ConstValue::I32(lhs.to_i32().wrapping_mul(rhs.to_i32())),
        ast::BinaryOp::BitAnd => ConstValue::I32(lhs.to_i32() & rhs.to_i32()),
        ast::BinaryOp::BitOr => ConstValue::I32(lhs.to_i32() | rhs.to_i32()),
        ast::BinaryOp::BitXor => ConstValue::I32(lhs.to_i32() ^ rhs.to_i32()),
        ast::BinaryOp::Shl | ast::BinaryOp::Shr => {
            let shift = rhs.to_i32();
            if !(0..32).contains(&shift) {
                return Err(CompileError::new(
                    "shift count in constant expression must be between 0 and 31",
                ));
            }
            if op == ast::BinaryOp::Shl {
                ConstValue::I32(lhs.to_i32().wrapping_shl(shift as u32))
            } else {
                ConstValue::I32(lhs.to_i32().wrapping_shr(shift as u32))
            }
        }
        ast::BinaryOp::Div => {
            if rhs.to_i32() == 0 {
                return Err(CompileError::new("division by zero in constant expression"));
            }
            ConstValue::I32(lhs.to_i32().wrapping_div(rhs.to_i32()))
        }
        ast::BinaryOp::Rem => {
            if use_float {
                return Err(CompileError::new("float remainder is not supported"));
            }
            if rhs.to_i32() == 0 {
                return Err(CompileError::new(
                    "remainder by zero in constant expression",
                ));
            }
            ConstValue::I32(lhs.to_i32().wrapping_rem(rhs.to_i32()))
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
