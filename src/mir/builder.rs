use std::collections::BTreeMap;

use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::symbol::{FunctionSig, Symbol, SymbolId, SymbolKind};
use crate::hir::tree::{
    HirBinaryOp, HirBlock, HirBlockItem, HirDecl, HirExpr, HirExprKind, HirForInit, HirFunction,
    HirInit, HirPlace, HirPlaceProjection, HirProgram, HirStmt, HirSwitchArm, HirSwitchLabel,
    HirUnaryOp, HirUpdateOp, PlaceType, VectorIntrinsic,
};
use crate::hir::type_context::ObjectLayout;
use crate::hir::types::{ConstValue, HirType, ScalarType, ValueType, product_or_one};
use crate::mir::tree::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement,
    SwitchIntCase, Terminator,
};

pub fn build_mir(hir: &HirProgram) -> Result<MirProgram, CompileError> {
    MirBuilder::new().build(hir)
}

pub struct MirBuilder;

impl MirBuilder {
    pub fn new() -> Self {
        Self
    }

    pub fn build(self, hir: &HirProgram) -> Result<MirProgram, CompileError> {
        let globals =
            hir.globals
                .iter()
                .map(|global| {
                    let symbol = hir.symbols.get(global.symbol).ok_or_else(|| {
                        CompileError::new("internal error: invalid global symbol")
                    })?;
                    Ok(MirGlobal {
                        symbol: global.symbol,
                        ty: MirType::from_hir(symbol.ty),
                        object: object_type(hir, symbol)?,
                        layout: object_layout(hir, symbol.id)?,
                        init: global.init.clone(),
                        compiler_internal: false,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;

        let functions = hir
            .functions
            .iter()
            .map(|function| FunctionBuilder::new(hir, function).build())
            .collect::<Result<Vec<_>, _>>()?;

        Ok(MirProgram {
            symbols: hir.symbols.clone(),
            globals,
            functions,
        })
    }
}

impl Default for MirBuilder {
    fn default() -> Self {
        Self::new()
    }
}

struct FunctionBuilder<'a> {
    hir: &'a HirProgram,
    function: &'a HirFunction,
    locals: Arena<LocalDecl>,
    blocks: Arena<BasicBlock>,
    current: BasicBlockId,
    local_for_symbol: BTreeMap<u32, LocalId>,
    control_stack: Vec<ControlTargets>,
}

#[derive(Clone, Copy)]
struct ControlTargets {
    break_target: BasicBlockId,
    continue_target: Option<BasicBlockId>,
}

#[derive(Clone)]
struct TypedOperand {
    operand: Operand,
    ty: ValueType,
}

impl<'a> FunctionBuilder<'a> {
    fn new(hir: &'a HirProgram, function: &'a HirFunction) -> Self {
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        Self {
            hir,
            function,
            locals: Arena::new(),
            blocks,
            current: entry,
            local_for_symbol: BTreeMap::new(),
            control_stack: Vec::new(),
        }
    }

    fn build(mut self) -> Result<MirFunction, CompileError> {
        let sig = self.function_sig()?;
        let entry = self.current;
        for param in &self.function.params {
            self.ensure_symbol_local(param.symbol, LocalKind::Param)?;
        }
        self.lower_block(&self.function.body)?;
        if !self.current_is_terminated() {
            if sig.ret == HirType::Void {
                self.set_terminator(Terminator::Return(None))?;
            } else if self.symbol(self.function.symbol)?.name == "main" {
                let Some(ret_ty) = sig.ret.scalar() else {
                    return Err(CompileError::new(
                        "entry function has a non-scalar return type",
                    ));
                };
                self.set_terminator(Terminator::Return(Some(Operand::Const(ConstValue::zero(
                    ret_ty,
                )))))?;
            }
        }
        Ok(MirFunction {
            symbol: self.function.symbol,
            sig,
            locals: self.locals,
            blocks: self.blocks,
            entry,
        })
    }

    fn function_sig(&self) -> Result<FunctionSig, CompileError> {
        self.symbol(self.function.symbol)?
            .signature
            .clone()
            .ok_or_else(|| CompileError::new("internal error: missing function signature"))
    }

    fn lower_block(&mut self, block: &HirBlock) -> Result<(), CompileError> {
        for item in &block.items {
            self.ensure_open_block();
            match item {
                HirBlockItem::Decl(decl) => self.lower_decl(decl)?,
                HirBlockItem::Stmt(stmt) => self.lower_stmt(stmt)?,
            }
        }
        Ok(())
    }

    fn lower_decl(&mut self, decl: &HirDecl) -> Result<(), CompileError> {
        let local = self.ensure_symbol_local(decl.symbol, LocalKind::Source)?;
        let place = Place::Local(local);
        let Some(init) = &decl.init else {
            return Ok(());
        };
        match init {
            HirInit::Scalar(expr) => {
                let value = self.lower_expr(expr)?.operand;
                self.push_statement(Statement::Assign {
                    place,
                    rvalue: Rvalue::Use(value),
                })?;
            }
            HirInit::Aggregate(init) => {
                self.push_statement(Statement::ZeroInit {
                    place: place.clone(),
                    elements: product_or_one(&init.dims),
                    element: init.element,
                })?;
                for (index, expr) in init.elements.iter().enumerate() {
                    let Some(expr) = expr else {
                        continue;
                    };
                    let value = self.lower_expr(expr)?.operand;
                    let element_place = Place::Index {
                        base: Box::new(place.clone()),
                        index: Operand::Const(ConstValue::I32(index as i32)),
                        stride: 1,
                        element: init.element,
                    };
                    self.push_statement(Statement::Assign {
                        place: element_place,
                        rvalue: Rvalue::Use(value),
                    })?;
                }
            }
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &HirStmt) -> Result<(), CompileError> {
        match stmt {
            HirStmt::Block(block) => self.lower_block(block),
            HirStmt::Empty => Ok(()),
            HirStmt::Expr(expr) => {
                self.lower_expr_maybe_void(expr)?;
                Ok(())
            }
            HirStmt::Assign { target, value } => {
                if matches!(target.result, PlaceType::CommonCPointer { .. }) {
                    let target = self.lower_place(target)?;
                    let value = self.lower_expr(value)?.operand;
                    return self.push_statement(Statement::StorePointer {
                        place: target,
                        value,
                        pointee: ScalarType::I32,
                    });
                }
                let target = self.lower_place(target)?;
                let value = self.lower_expr(value)?.operand;
                self.push_statement(Statement::Assign {
                    place: target,
                    rvalue: Rvalue::Use(value),
                })
            }
            HirStmt::If {
                cond,
                then_branch,
                else_branch,
            } => self.lower_if(cond, then_branch, else_branch.as_deref()),
            HirStmt::While { cond, body } => self.lower_while(cond, body),
            HirStmt::For {
                init,
                cond,
                step,
                body,
            } => self.lower_for(init.as_ref(), cond.as_ref(), step.as_ref(), body),
            HirStmt::DoWhile { body, cond } => self.lower_do_while(body, cond),
            HirStmt::Switch {
                discr,
                prologue,
                arms,
            } => self.lower_switch(discr, prologue, arms),
            HirStmt::Break => {
                let Some(targets) = self.control_stack.last().copied() else {
                    return Err(CompileError::new("break used outside loop or switch"));
                };
                self.set_terminator(Terminator::Goto(targets.break_target))
            }
            HirStmt::Continue => {
                let Some(continue_target) = self
                    .control_stack
                    .iter()
                    .rev()
                    .find_map(|targets| targets.continue_target)
                else {
                    return Err(CompileError::new("continue used outside loop"));
                };
                self.set_terminator(Terminator::Goto(continue_target))
            }
            HirStmt::Return(expr) => {
                let value = expr
                    .as_ref()
                    .map(|expr| self.lower_expr(expr).map(|value| value.operand))
                    .transpose()?;
                self.set_terminator(Terminator::Return(value))
            }
        }
    }

    fn lower_if(
        &mut self,
        cond: &HirExpr,
        then_branch: &HirStmt,
        else_branch: Option<&HirStmt>,
    ) -> Result<(), CompileError> {
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.lower_condition(cond, then_bb, else_bb)?;

        self.current = then_bb;
        self.lower_stmt(then_branch)?;
        self.goto_if_open(join_bb)?;

        self.current = else_bb;
        if let Some(else_branch) = else_branch {
            self.lower_stmt(else_branch)?;
        }
        self.goto_if_open(join_bb)?;

        self.current = join_bb;
        Ok(())
    }

    fn lower_while(&mut self, cond: &HirExpr, body: &HirStmt) -> Result<(), CompileError> {
        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let exit_bb = self.new_block();
        self.goto_if_open(head_bb)?;

        self.current = head_bb;
        self.lower_condition(cond, body_bb, exit_bb)?;

        self.current = body_bb;
        self.control_stack.push(ControlTargets {
            break_target: exit_bb,
            continue_target: Some(head_bb),
        });
        self.lower_stmt(body)?;
        self.control_stack.pop();
        self.goto_if_open(head_bb)?;

        self.current = exit_bb;
        Ok(())
    }

    fn lower_for(
        &mut self,
        init: Option<&HirForInit>,
        cond: Option<&HirExpr>,
        step: Option<&HirExpr>,
        body: &HirStmt,
    ) -> Result<(), CompileError> {
        match init {
            Some(HirForInit::Decls(decls)) => {
                for decl in decls {
                    self.lower_decl(decl)?;
                }
            }
            Some(HirForInit::Expr(expr)) => {
                self.lower_expr_maybe_void(expr)?;
            }
            None => {}
        }

        let head_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();
        self.goto_if_open(head_bb)?;

        self.current = head_bb;
        if let Some(cond) = cond {
            self.lower_condition(cond, body_bb, exit_bb)?;
        } else {
            self.set_terminator(Terminator::Goto(body_bb))?;
        }

        self.current = body_bb;
        self.control_stack.push(ControlTargets {
            break_target: exit_bb,
            continue_target: Some(step_bb),
        });
        self.lower_stmt(body)?;
        self.control_stack.pop();
        self.goto_if_open(step_bb)?;

        self.current = step_bb;
        if let Some(step) = step {
            self.lower_expr_maybe_void(step)?;
        }
        self.goto_if_open(head_bb)?;

        self.current = exit_bb;
        Ok(())
    }

    fn lower_do_while(&mut self, body: &HirStmt, cond: &HirExpr) -> Result<(), CompileError> {
        let body_bb = self.new_block();
        let cond_bb = self.new_block();
        let exit_bb = self.new_block();
        self.goto_if_open(body_bb)?;

        self.current = body_bb;
        self.control_stack.push(ControlTargets {
            break_target: exit_bb,
            continue_target: Some(cond_bb),
        });
        self.lower_stmt(body)?;
        self.control_stack.pop();
        self.goto_if_open(cond_bb)?;

        self.current = cond_bb;
        self.lower_condition(cond, body_bb, exit_bb)?;

        self.current = exit_bb;
        Ok(())
    }

    fn lower_switch(
        &mut self,
        discr: &HirExpr,
        prologue: &HirBlock,
        arms: &[HirSwitchArm],
    ) -> Result<(), CompileError> {
        if discr.ty != ValueType::Scalar(ScalarType::I32) {
            return Err(CompileError::new(
                "internal error: switch discriminant must be i32",
            ));
        }
        let discr = self.lower_expr(discr)?;
        let discr = self.materialize_operand(discr.operand, ScalarType::I32)?;
        let exit_bb = self.new_block();
        let arm_blocks = (0..arms.len())
            .map(|_| self.new_block())
            .collect::<Vec<_>>();
        let mut cases = Vec::new();
        let mut default_target = exit_bb;
        for (arm, target) in arms.iter().zip(arm_blocks.iter().copied()) {
            match arm.label {
                HirSwitchLabel::Case(value) => cases.push(SwitchIntCase { value, target }),
                HirSwitchLabel::Default => default_target = target,
            }
        }
        self.set_terminator(Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        })?;

        self.control_stack.push(ControlTargets {
            break_target: exit_bb,
            continue_target: None,
        });
        if !prologue.items.is_empty() {
            self.current = self.new_block();
            self.lower_block(prologue)?;
        }
        for (index, arm) in arms.iter().enumerate() {
            let current = arm_blocks
                .get(index)
                .copied()
                .ok_or_else(|| CompileError::new("internal error: missing switch arm block"))?;
            self.current = current;
            self.lower_block(&arm.body)?;
            let fallthrough = arm_blocks.get(index + 1).copied().unwrap_or(exit_bb);
            self.goto_if_open(fallthrough)?;
        }
        self.control_stack.pop();
        self.current = exit_bb;
        Ok(())
    }

    fn lower_expr_maybe_void(
        &mut self,
        expr: &HirExpr,
    ) -> Result<Option<TypedOperand>, CompileError> {
        if expr.ty == ValueType::Void {
            self.lower_void_expr(expr)?;
            Ok(None)
        } else {
            Ok(Some(self.lower_expr(expr)?))
        }
    }

    fn lower_void_expr(&mut self, expr: &HirExpr) -> Result<(), CompileError> {
        match &expr.kind {
            HirExprKind::Call { callee, args } => {
                self.lower_call(*callee, args, ValueType::Void)?;
                Ok(())
            }
            HirExprKind::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                self.lower_condition(cond, then_bb, else_bb)?;

                self.current = then_bb;
                self.lower_expr_maybe_void(then_expr)?;
                self.goto_if_open(join_bb)?;

                self.current = else_bb;
                self.lower_expr_maybe_void(else_expr)?;
                self.goto_if_open(join_bb)?;

                self.current = join_bb;
                Ok(())
            }
            HirExprKind::VectorIntrinsic { intrinsic, args } if intrinsic.is_void() => {
                let callee = self.vector_intrinsic_symbol(*intrinsic)?;
                self.lower_call(callee, args, ValueType::Void)?;
                Ok(())
            }
            _ => Err(CompileError::new(
                "internal error: non-call void expression in HIR",
            )),
        }
    }

    fn lower_expr(&mut self, expr: &HirExpr) -> Result<TypedOperand, CompileError> {
        match &expr.kind {
            HirExprKind::Const(value) => Ok(TypedOperand {
                operand: Operand::Const(*value),
                ty: expr.ty,
            }),
            HirExprKind::Place(place) => self.lower_place_expr(place, expr.ty),
            HirExprKind::AddressOf(place) => {
                let place = self.lower_place(place)?;
                let local = self.new_temp(MirType::from_value(expr.ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::AddressOf(place),
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
            HirExprKind::Call { callee, args } => self.lower_call(*callee, args, expr.ty),
            HirExprKind::Unary {
                op: HirUnaryOp::BitNot,
                expr: inner,
            } => {
                let value = self.lower_expr(inner)?;
                let Some(ty) = value.ty.scalar() else {
                    return Err(CompileError::new("bitwise not operand must be scalar"));
                };
                let local = self.new_temp(MirType::from_value(value.ty));
                let mask = ConstValue::Integer { bits: u64::MAX, ty }.cast_to(ty);
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::BitXor,
                        lhs: value.operand,
                        rhs: Operand::Const(mask),
                        ty,
                    },
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
            HirExprKind::Unary { op, expr: inner } => {
                let value = self.lower_expr(inner)?;
                let scalar = value
                    .ty
                    .scalar()
                    .ok_or_else(|| CompileError::new("unary MIR operand must be scalar"))?;
                let local = self.new_temp(MirType::from_value(expr.ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Unary {
                        op: map_unary_op(*op)?,
                        arg: value.operand,
                        ty: scalar,
                    },
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
            HirExprKind::Binary { op, lhs, rhs }
                if matches!(op, HirBinaryOp::And | HirBinaryOp::Or) =>
            {
                self.lower_short_circuit_value(*op, lhs, rhs)
            }
            HirExprKind::Binary { op, lhs, rhs } => {
                let lhs = self.lower_expr(lhs)?;
                let mut rhs = self.lower_expr(rhs)?;
                if matches!(op, HirBinaryOp::Shl | HirBinaryOp::Shr) {
                    let lhs_ty = lhs
                        .ty
                        .scalar()
                        .ok_or_else(|| CompileError::new("shift lhs must be scalar"))?;
                    let rhs_ty = rhs
                        .ty
                        .scalar()
                        .ok_or_else(|| CompileError::new("shift rhs must be scalar"))?;
                    rhs.operand = self.cast_operand(rhs.operand, rhs_ty, lhs_ty)?;
                    rhs.ty = ValueType::Scalar(lhs_ty);
                }
                let ty = binary_operand_ty(*op, lhs.ty, rhs.ty)?;
                let local = self.new_temp(MirType::from_value(expr.ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Binary {
                        op: map_binary_op(*op),
                        lhs: lhs.operand,
                        rhs: rhs.operand,
                        ty,
                    },
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
            HirExprKind::Conditional {
                cond,
                then_expr,
                else_expr,
            } => self.lower_conditional_value(cond, then_expr, else_expr, expr.ty),
            HirExprKind::Assign { target, value } => {
                self.lower_assignment_expr(target, value, expr.ty)
            }
            HirExprKind::CompoundAssign {
                target,
                op,
                rhs,
                operation_ty,
            } => self.lower_compound_assignment(target, *op, rhs, *operation_ty, expr.ty),
            HirExprKind::Update { target, op, prefix } => {
                self.lower_update_expr(target, *op, *prefix, expr.ty)
            }
            HirExprKind::Cast { expr: inner, to } => {
                let value = self.lower_expr(inner)?;
                let from = value
                    .ty
                    .scalar()
                    .ok_or_else(|| CompileError::new("cast source must be scalar"))?;
                let local = self.new_temp(MirType::from_value(expr.ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Cast {
                        arg: value.operand,
                        from,
                        to: *to,
                    },
                })?;
                Ok(self.copy_local(local, expr.ty))
            }
            HirExprKind::VectorIntrinsic { intrinsic, args } => {
                self.lower_vector_intrinsic(*intrinsic, args, expr.ty)
            }
        }
    }

    fn lower_vector_intrinsic(
        &mut self,
        intrinsic: VectorIntrinsic,
        args: &[HirExpr],
        result_ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        if intrinsic.is_void() {
            return Err(CompileError::new(
                "internal error: RVV store used as a value",
            ));
        }
        let callee = self.vector_intrinsic_symbol(intrinsic)?;
        self.lower_call(callee, args, result_ty)
    }

    fn vector_intrinsic_symbol(
        &self,
        intrinsic: VectorIntrinsic,
    ) -> Result<SymbolId, CompileError> {
        self.hir
            .symbols
            .iter()
            .find_map(|(id, symbol)| (symbol.name == intrinsic.source_name()).then_some(id))
            .ok_or_else(|| {
                CompileError::new(format!(
                    "internal error: missing symbol for RVV intrinsic '{}'",
                    intrinsic.source_name()
                ))
            })
    }

    fn lower_conditional_value(
        &mut self,
        cond: &HirExpr,
        then_expr: &HirExpr,
        else_expr: &HirExpr,
        ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        let scalar = ty
            .scalar()
            .ok_or_else(|| CompileError::new("conditional value must have scalar type"))?;
        let result = self.new_temp(MirType::from_value(ty));
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.lower_condition(cond, then_bb, else_bb)?;

        self.current = then_bb;
        let then_value = self.lower_expr(then_expr)?.operand;
        self.push_statement(Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Use(then_value),
        })?;
        self.goto_if_open(join_bb)?;

        self.current = else_bb;
        let else_value = self.lower_expr(else_expr)?.operand;
        self.push_statement(Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Use(else_value),
        })?;
        self.goto_if_open(join_bb)?;

        self.current = join_bb;
        Ok(TypedOperand {
            operand: Operand::Copy(Box::new(Place::Local(result))),
            ty: ValueType::Scalar(scalar),
        })
    }

    fn lower_assignment_expr(
        &mut self,
        target: &HirPlace,
        value: &HirExpr,
        ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        if matches!(target.result, PlaceType::CommonCPointer { .. }) {
            let target = self.lower_place(target)?;
            let value = self.lower_expr(value)?.operand;
            self.push_statement(Statement::StorePointer {
                place: target,
                value: value.clone(),
                pointee: ScalarType::I32,
            })?;
            return Ok(TypedOperand { operand: value, ty });
        }
        let scalar = ty
            .scalar()
            .ok_or_else(|| CompileError::new("assignment expression must be scalar"))?;
        if let Some(bit_field) = place_bit_field(target) {
            let value = self.lower_expr(value)?.operand;
            let stored = self.materialize_operand(value, scalar)?;
            self.assign_bit_field(target, stored.clone(), bit_field)?;
            return Ok(TypedOperand {
                operand: stored,
                ty,
            });
        }
        let target = self.lower_place(target)?;
        let value = self.lower_expr(value)?.operand;
        let stored = self.materialize_operand(value, scalar)?;
        self.push_statement(Statement::Assign {
            place: target,
            rvalue: Rvalue::Use(stored.clone()),
        })?;
        Ok(TypedOperand {
            operand: stored,
            ty,
        })
    }

    fn lower_compound_assignment(
        &mut self,
        target: &HirPlace,
        op: HirBinaryOp,
        rhs: &HirExpr,
        operation_ty: ScalarType,
        result_ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        let target_ty = result_ty
            .scalar()
            .ok_or_else(|| CompileError::new("compound assignment result must be scalar"))?;
        if place_bit_field(target).is_some() {
            return Err(CompileError::new(
                "compound assignment to bit-field is not supported in the current CommonC ABI",
            ));
        }
        let target = self.lower_place_for_write(target)?;
        let old = self.materialize_operand(Operand::Copy(Box::new(target.clone())), target_ty)?;
        let old = self.cast_operand(old, target_ty, operation_ty)?;
        let rhs = self.lower_expr(rhs)?.operand;
        let computed_local = self.new_temp(MirType::from_hir(operation_ty.as_hir_type()));
        self.push_statement(Statement::Assign {
            place: Place::Local(computed_local),
            rvalue: Rvalue::Binary {
                op: map_binary_op(op),
                lhs: old,
                rhs,
                ty: operation_ty,
            },
        })?;
        let computed = Operand::Copy(Box::new(Place::Local(computed_local)));
        let stored = self.cast_operand(computed, operation_ty, target_ty)?;
        let stored = self.materialize_operand(stored, target_ty)?;
        self.push_statement(Statement::Assign {
            place: target,
            rvalue: Rvalue::Use(stored.clone()),
        })?;
        Ok(TypedOperand {
            operand: stored,
            ty: result_ty,
        })
    }

    fn lower_update_expr(
        &mut self,
        target: &HirPlace,
        op: HirUpdateOp,
        prefix: bool,
        ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        let scalar = ty
            .scalar()
            .ok_or_else(|| CompileError::new("update expression must be scalar"))?;
        if place_bit_field(target).is_some() {
            return Err(CompileError::new(
                "increment/decrement of bit-field is not supported in the current CommonC ABI",
            ));
        }
        let target = self.lower_place_for_write(target)?;
        let old = self.materialize_operand(Operand::Copy(Box::new(target.clone())), scalar)?;
        let one = match scalar {
            ScalarType::I32 => ConstValue::I32(1),
            ScalarType::F32 => ConstValue::F32(1.0f32.to_bits()),
            ScalarType::F64 => ConstValue::F64(1.0f64.to_bits()),
            ScalarType::CInteger(_) => ConstValue::Integer {
                bits: 1,
                ty: scalar,
            },
        };
        let updated_local = self.new_temp(MirType::from_hir(scalar.as_hir_type()));
        self.push_statement(Statement::Assign {
            place: Place::Local(updated_local),
            rvalue: Rvalue::Binary {
                op: match op {
                    HirUpdateOp::Increment => MirBinaryOp::Add,
                    HirUpdateOp::Decrement => MirBinaryOp::Sub,
                },
                lhs: old.clone(),
                rhs: Operand::Const(one),
                ty: scalar,
            },
        })?;
        let updated = Operand::Copy(Box::new(Place::Local(updated_local)));
        self.push_statement(Statement::Assign {
            place: target,
            rvalue: Rvalue::Use(updated.clone()),
        })?;
        Ok(TypedOperand {
            operand: if prefix { updated } else { old },
            ty,
        })
    }

    fn cast_operand(
        &mut self,
        operand: Operand,
        from: ScalarType,
        to: ScalarType,
    ) -> Result<Operand, CompileError> {
        if from == to {
            return Ok(operand);
        }
        let local = self.new_temp(MirType::from_hir(to.as_hir_type()));
        self.push_statement(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Cast {
                arg: operand,
                from,
                to,
            },
        })?;
        Ok(Operand::Copy(Box::new(Place::Local(local))))
    }

    fn materialize_operand(
        &mut self,
        operand: Operand,
        ty: ScalarType,
    ) -> Result<Operand, CompileError> {
        let local = self.new_temp(MirType::from_hir(ty.as_hir_type()));
        self.push_statement(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(operand),
        })?;
        Ok(Operand::Copy(Box::new(Place::Local(local))))
    }

    fn lower_place_expr(
        &mut self,
        hir_place: &HirPlace,
        ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        if let Some(bit_field) = place_bit_field(hir_place) {
            return self.lower_bit_field_expr(hir_place, ty, bit_field);
        }
        let place = self.lower_place(hir_place)?;
        match &hir_place.result {
            PlaceType::Scalar(_) => Ok(TypedOperand {
                operand: Operand::Copy(Box::new(place)),
                ty,
            }),
            PlaceType::Array(_) => {
                let local = self.new_temp(MirType::from_value(ty));
                self.push_statement(Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::AddressOf(place),
                })?;
                Ok(self.copy_local(local, ty))
            }
            PlaceType::Pointer { .. } => {
                let symbol = self.symbol(hir_place.base)?;
                if hir_place.projections.is_empty() && matches!(symbol.ty, HirType::Pointer { .. })
                {
                    Ok(TypedOperand {
                        operand: Operand::Copy(Box::new(place)),
                        ty,
                    })
                } else {
                    let local = self.new_temp(MirType::from_value(ty));
                    self.push_statement(Statement::Assign {
                        place: Place::Local(local),
                        rvalue: Rvalue::AddressOf(place),
                    })?;
                    Ok(self.copy_local(local, ty))
                }
            }
            PlaceType::CommonCPointer { .. } => Ok(TypedOperand {
                operand: self.lower_common_c_pointer_value(hir_place, place)?,
                ty,
            }),
            PlaceType::CommonCObject { .. } => Err(CompileError::new(
                "CommonC aggregate value use requires psABI lowering and is not supported",
            )),
            PlaceType::Vector(_) => Ok(TypedOperand {
                operand: Operand::Copy(Box::new(place)),
                ty,
            }),
            PlaceType::Mask(_) => Ok(TypedOperand {
                operand: Operand::Copy(Box::new(place)),
                ty,
            }),
        }
    }

    fn lower_call(
        &mut self,
        callee: SymbolId,
        args: &[HirExpr],
        ty: ValueType,
    ) -> Result<TypedOperand, CompileError> {
        let mut mir_args = Vec::new();
        for arg in args {
            mir_args.push(self.lower_expr(arg)?.operand);
        }
        let destination = if ty == ValueType::Void {
            None
        } else {
            Some(Place::Local(self.new_temp(MirType::from_value(ty))))
        };
        let target = self.new_block();
        self.set_terminator(Terminator::Call {
            callee,
            args: mir_args,
            destination: destination.clone(),
            target,
        })?;
        self.current = target;
        match destination {
            Some(Place::Local(local)) => Ok(self.copy_local(local, ty)),
            None => Ok(TypedOperand {
                operand: Operand::Const(ConstValue::I32(0)),
                ty: ValueType::Void,
            }),
            Some(_) => Err(CompileError::new(
                "internal error: call destination must be local",
            )),
        }
    }

    fn lower_short_circuit_value(
        &mut self,
        op: HirBinaryOp,
        lhs: &HirExpr,
        rhs: &HirExpr,
    ) -> Result<TypedOperand, CompileError> {
        let result = self.new_temp(MirType::I32);
        let true_bb = self.new_block();
        let false_bb = self.new_block();
        let join_bb = self.new_block();
        let rhs_bb = self.new_block();
        match op {
            HirBinaryOp::And => {
                self.lower_condition(lhs, rhs_bb, false_bb)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_bb, false_bb)?;
            }
            HirBinaryOp::Or => {
                self.lower_condition(lhs, true_bb, rhs_bb)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_bb, false_bb)?;
            }
            _ => {
                return Err(CompileError::new(
                    "internal error: expected short-circuit operator",
                ));
            }
        }

        self.current = true_bb;
        self.push_statement(Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
        })?;
        self.goto_if_open(join_bb)?;

        self.current = false_bb;
        self.push_statement(Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        })?;
        self.goto_if_open(join_bb)?;

        self.current = join_bb;
        Ok(self.copy_local(result, ValueType::Scalar(ScalarType::I32)))
    }

    fn lower_condition(
        &mut self,
        expr: &HirExpr,
        true_target: BasicBlockId,
        false_target: BasicBlockId,
    ) -> Result<(), CompileError> {
        match &expr.kind {
            HirExprKind::Binary {
                op: HirBinaryOp::And,
                lhs,
                rhs,
            } => {
                let rhs_bb = self.new_block();
                self.lower_condition(lhs, rhs_bb, false_target)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_target, false_target)
            }
            HirExprKind::Binary {
                op: HirBinaryOp::Or,
                lhs,
                rhs,
            } => {
                let rhs_bb = self.new_block();
                self.lower_condition(lhs, true_target, rhs_bb)?;
                self.current = rhs_bb;
                self.lower_condition(rhs, true_target, false_target)
            }
            _ => {
                let value = self.lower_expr(expr)?;
                let discr = self.truth_operand(value)?;
                self.set_terminator(Terminator::SwitchBool {
                    discr,
                    false_target,
                    true_target,
                })
            }
        }
    }

    fn truth_operand(&mut self, value: TypedOperand) -> Result<Operand, CompileError> {
        let scalar = value
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("condition must be scalar"))?;
        let local = self.new_temp(MirType::I32);
        self.push_statement(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs: value.operand,
                rhs: Operand::Const(ConstValue::zero(scalar)),
                ty: scalar,
            },
        })?;
        Ok(Operand::Copy(Box::new(Place::Local(local))))
    }

    fn lower_place(&mut self, place: &HirPlace) -> Result<Place, CompileError> {
        self.lower_place_with_stable_indices(place, false)
    }

    fn lower_place_for_write(&mut self, place: &HirPlace) -> Result<Place, CompileError> {
        self.lower_place_with_stable_indices(place, true)
    }

    fn lower_place_with_stable_indices(
        &mut self,
        place: &HirPlace,
        stabilize_indices: bool,
    ) -> Result<Place, CompileError> {
        let symbol = self.symbol(place.base)?.clone();
        let mut out = self.base_place(&symbol, !place.projections.is_empty())?;
        let mut pending_byte_offset = 0u64;
        for (projection_index, projection) in place.projections.iter().enumerate() {
            match projection {
                HirPlaceProjection::Index {
                    index,
                    stride,
                    result,
                } => {
                    let value = self.lower_expr(index)?;
                    let operand = value.operand;
                    let value = if stabilize_indices && !matches!(&operand, Operand::Const(_)) {
                        let scalar = value.ty.scalar().ok_or_else(|| {
                            CompileError::new("internal error: array index must be scalar")
                        })?;
                        self.materialize_operand(operand, scalar)?
                    } else {
                        operand
                    };
                    if matches!(result, PlaceType::CommonCObject { .. }) {
                        return Err(CompileError::new(
                            "CommonC record array indexing requires byte-address MIR places",
                        ));
                    }
                    if pending_byte_offset != 0 {
                        out = place_index_for_byte_offset(out, pending_byte_offset, result)?;
                        pending_byte_offset = 0;
                    }
                    out = Place::Index {
                        base: Box::new(out),
                        index: value,
                        stride: *stride,
                        element: place_type_element(result).unwrap_or(ScalarType::I32),
                    };
                }
                HirPlaceProjection::Field { offset, result, .. } => {
                    pending_byte_offset = pending_byte_offset
                        .checked_add(*offset)
                        .ok_or_else(|| CompileError::new("CommonC field offset overflows u64"))?;
                    if matches!(result, PlaceType::CommonCObject { .. }) {
                        continue;
                    }
                    out = place_index_for_byte_offset(out, pending_byte_offset, result)?;
                    pending_byte_offset = 0;
                    if projection_index + 1 < place.projections.len()
                        && matches!(result, PlaceType::CommonCPointer { .. })
                    {
                        out = self.materialize_common_c_pointer_place(out)?;
                    }
                }
                HirPlaceProjection::DerefField { offset, result, .. } => {
                    pending_byte_offset = pending_byte_offset
                        .checked_add(*offset)
                        .ok_or_else(|| CompileError::new("CommonC field offset overflows u64"))?;
                    if matches!(result, PlaceType::CommonCObject { .. }) {
                        continue;
                    }
                    out = place_index_for_byte_offset(out, pending_byte_offset, result)?;
                    pending_byte_offset = 0;
                    if projection_index + 1 < place.projections.len()
                        && matches!(result, PlaceType::CommonCPointer { .. })
                    {
                        out = self.materialize_common_c_pointer_place(out)?;
                    }
                }
            }
        }
        if pending_byte_offset != 0 {
            return Err(CompileError::new(
                "CommonC aggregate place requires byte-address MIR places",
            ));
        }
        Ok(out)
    }

    fn lower_common_c_pointer_value(
        &mut self,
        hir_place: &HirPlace,
        place: Place,
    ) -> Result<Operand, CompileError> {
        let symbol = self.symbol(hir_place.base)?;
        if hir_place.projections.is_empty() && matches!(symbol.ty, HirType::Pointer { .. }) {
            return Ok(Operand::Copy(Box::new(place)));
        }
        let local = self.new_temp(MirType::Pointer {
            pointee: ScalarType::I32,
        });
        self.push_statement(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::LoadPointer {
                place,
                pointee: ScalarType::I32,
            },
        })?;
        Ok(Operand::Copy(Box::new(Place::Local(local))))
    }

    fn materialize_common_c_pointer_place(&mut self, place: Place) -> Result<Place, CompileError> {
        let local = self.new_temp(MirType::Pointer {
            pointee: ScalarType::I32,
        });
        self.push_statement(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::LoadPointer {
                place,
                pointee: ScalarType::I32,
            },
        })?;
        Ok(Place::Deref(local))
    }

    fn lower_bit_field_expr(
        &mut self,
        hir_place: &HirPlace,
        ty: ValueType,
        bit_field: crate::hir::BitFieldLayout,
    ) -> Result<TypedOperand, CompileError> {
        let scalar = ty
            .scalar()
            .ok_or_else(|| CompileError::new("bit-field expression must be scalar"))?;
        if scalar != ScalarType::I32 {
            return Err(CompileError::new(
                "bit-field expression must be i32 in the current CommonC ABI",
            ));
        }
        let storage = self.lower_place(hir_place)?;
        let loaded = self.materialize_operand(Operand::Copy(Box::new(storage)), ScalarType::I32)?;
        let shifted = self.binary_i32(
            MirBinaryOp::Shr,
            loaded,
            Operand::Const(ConstValue::I32(i32::from(bit_field.bit_offset))),
        )?;
        let masked = self.binary_i32(
            MirBinaryOp::BitAnd,
            shifted,
            Operand::Const(ConstValue::I32(bit_mask_i32(bit_field.bit_width))),
        )?;
        let masked = self.sign_extend_bit_field(masked, bit_field)?;
        Ok(TypedOperand {
            operand: masked,
            ty,
        })
    }

    fn assign_bit_field(
        &mut self,
        hir_place: &HirPlace,
        value: Operand,
        bit_field: crate::hir::BitFieldLayout,
    ) -> Result<(), CompileError> {
        let storage = self.lower_place_for_write(hir_place)?;
        let old =
            self.materialize_operand(Operand::Copy(Box::new(storage.clone())), ScalarType::I32)?;
        let mask = bit_mask_i32(bit_field.bit_width);
        let shifted_mask = mask.wrapping_shl(u32::from(bit_field.bit_offset));
        let cleared = self.binary_i32(
            MirBinaryOp::BitAnd,
            old,
            Operand::Const(ConstValue::I32(!shifted_mask)),
        )?;
        let narrowed = self.binary_i32(
            MirBinaryOp::BitAnd,
            value,
            Operand::Const(ConstValue::I32(mask)),
        )?;
        let shifted = self.binary_i32(
            MirBinaryOp::Shl,
            narrowed,
            Operand::Const(ConstValue::I32(i32::from(bit_field.bit_offset))),
        )?;
        let merged = self.binary_i32(MirBinaryOp::BitOr, cleared, shifted)?;
        self.push_statement(Statement::Assign {
            place: storage,
            rvalue: Rvalue::Use(merged),
        })
    }

    fn binary_i32(
        &mut self,
        op: MirBinaryOp,
        lhs: Operand,
        rhs: Operand,
    ) -> Result<Operand, CompileError> {
        let local = self.new_temp(MirType::I32);
        self.push_statement(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
        })?;
        Ok(Operand::Copy(Box::new(Place::Local(local))))
    }

    fn sign_extend_bit_field(
        &mut self,
        value: Operand,
        bit_field: crate::hir::BitFieldLayout,
    ) -> Result<Operand, CompileError> {
        if bit_field.bit_width >= 32 {
            return Ok(value);
        }
        let sign_bit = 1i32.wrapping_shl(u32::from(bit_field.bit_width - 1));
        let biased = self.binary_i32(
            MirBinaryOp::BitXor,
            value,
            Operand::Const(ConstValue::I32(sign_bit)),
        )?;
        self.binary_i32(
            MirBinaryOp::Sub,
            biased,
            Operand::Const(ConstValue::I32(sign_bit)),
        )
    }

    fn base_place(&mut self, symbol: &Symbol, indexed: bool) -> Result<Place, CompileError> {
        match symbol.kind {
            SymbolKind::GlobalObject => Ok(Place::Global(symbol.id)),
            SymbolKind::ConstScalar | SymbolKind::LocalObject | SymbolKind::Param => {
                let local = self.ensure_symbol_local(
                    symbol.id,
                    symbol_local_kind(symbol.kind).unwrap_or(LocalKind::Source),
                )?;
                if indexed && matches!(symbol.ty, HirType::Pointer { .. }) {
                    Ok(Place::Deref(local))
                } else {
                    Ok(Place::Local(local))
                }
            }
            SymbolKind::Function | SymbolKind::RuntimeFunction => {
                Err(CompileError::new("function symbol is not a MIR place"))
            }
        }
    }

    fn ensure_symbol_local(
        &mut self,
        symbol_id: SymbolId,
        fallback_kind: LocalKind,
    ) -> Result<LocalId, CompileError> {
        if let Some(local) = self.local_for_symbol.get(&symbol_id.raw()).copied() {
            return Ok(local);
        }
        let symbol = self.symbol(symbol_id)?.clone();
        let local = self.locals.push(LocalDecl {
            name: Some(symbol.name.clone()),
            ty: MirType::from_hir(symbol.ty),
            object: object_type(self.hir, &symbol)?,
            kind: symbol_local_kind(symbol.kind).unwrap_or(fallback_kind),
        });
        self.local_for_symbol.insert(symbol_id.raw(), local);
        Ok(local)
    }

    fn new_temp(&mut self, ty: MirType) -> LocalId {
        self.locals.push(LocalDecl::temp(ty))
    }

    fn copy_local(&self, local: LocalId, ty: ValueType) -> TypedOperand {
        TypedOperand {
            operand: Operand::Copy(Box::new(Place::Local(local))),
            ty,
        }
    }

    fn new_block(&mut self) -> BasicBlockId {
        self.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        })
    }

    fn current_is_terminated(&self) -> bool {
        self.blocks
            .get(self.current)
            .is_some_and(|block| !matches!(block.terminator, Terminator::Unreachable))
    }

    fn ensure_open_block(&mut self) {
        if self.current_is_terminated() {
            self.current = self.new_block();
        }
    }

    fn push_statement(&mut self, statement: Statement) -> Result<(), CompileError> {
        self.ensure_open_block();
        let block = self
            .blocks
            .get_mut(self.current)
            .ok_or_else(|| CompileError::new("internal error: invalid MIR block"))?;
        block.statements.push(statement);
        Ok(())
    }

    fn set_terminator(&mut self, terminator: Terminator) -> Result<(), CompileError> {
        let block = self
            .blocks
            .get_mut(self.current)
            .ok_or_else(|| CompileError::new("internal error: invalid MIR block"))?;
        block.terminator = terminator;
        Ok(())
    }

    fn goto_if_open(&mut self, target: BasicBlockId) -> Result<(), CompileError> {
        if !self.current_is_terminated() {
            self.set_terminator(Terminator::Goto(target))?;
        }
        Ok(())
    }

    fn symbol(&self, id: SymbolId) -> Result<&Symbol, CompileError> {
        self.hir
            .symbols
            .get(id)
            .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
    }
}

fn object_type(hir: &HirProgram, symbol: &Symbol) -> Result<Option<MirObjectType>, CompileError> {
    let Some(array) = &symbol.array else {
        return Ok(None);
    };
    Ok(Some(MirObjectType {
        element: array.element,
        dims: array.dims.clone(),
        layout: object_layout(hir, symbol.id)?,
    }))
}

fn object_layout(hir: &HirProgram, symbol: SymbolId) -> Result<Option<ObjectLayout>, CompileError> {
    let Some(ty) = hir.symbol_type(symbol) else {
        return Ok(None);
    };
    let layout = hir
        .data_model()
        .data_layout()
        .object_layout(hir.type_context(), ty)
        .map_err(|error| CompileError::new(error.to_string()))?;
    if layout.size > i64::MAX as u64 {
        return Err(CompileError::new(
            "object exact layout size overflows codegen address range",
        ));
    }
    if layout.align > i64::MAX as u64 {
        return Err(CompileError::new(
            "object exact layout alignment overflows codegen address range",
        ));
    }
    Ok(Some(layout))
}

fn symbol_local_kind(kind: SymbolKind) -> Option<LocalKind> {
    match kind {
        SymbolKind::Param => Some(LocalKind::Param),
        SymbolKind::ConstScalar | SymbolKind::LocalObject => Some(LocalKind::Source),
        SymbolKind::GlobalObject | SymbolKind::Function | SymbolKind::RuntimeFunction => None,
    }
}

fn place_type_element(place: &PlaceType) -> Option<ScalarType> {
    match place {
        PlaceType::Scalar(scalar) => Some(*scalar),
        PlaceType::Array(array) => Some(array.element),
        PlaceType::Pointer { pointee, .. } => Some(*pointee),
        PlaceType::CommonCObject { .. } | PlaceType::CommonCPointer { .. } => None,
        PlaceType::Vector(_) | PlaceType::Mask(_) => None,
    }
}

fn place_index_for_byte_offset(
    base: Place,
    byte_offset: u64,
    result: &PlaceType,
) -> Result<Place, CompileError> {
    if matches!(result, PlaceType::Pointer { .. }) {
        return Err(CompileError::new(
            "CommonC scalar pointer-valued record fields require pointer-slot MIR lowering",
        ));
    }
    let unit = place_projection_unit_bytes(result);
    if byte_offset % unit != 0 {
        return Err(CompileError::new(
            "CommonC field offset is not representable by scalar MIR places",
        ));
    }
    let offset = i32::try_from(byte_offset / unit)
        .map_err(|_| CompileError::new("CommonC field offset overflows MIR index"))?;
    Ok(place_index_for_projection(base, offset, result))
}

fn place_index_for_projection(base: Place, offset: i32, result: &PlaceType) -> Place {
    match result {
        PlaceType::CommonCPointer { .. } => Place::PointerIndex {
            base: Box::new(base),
            index: Operand::Const(ConstValue::I32(offset)),
            stride: 1,
            pointee: ScalarType::I32,
        },
        _ => Place::Index {
            base: Box::new(base),
            index: Operand::Const(ConstValue::I32(offset)),
            stride: 1,
            element: place_type_element(result).unwrap_or(ScalarType::I32),
        },
    }
}

fn place_projection_unit_bytes(result: &PlaceType) -> u64 {
    match result {
        PlaceType::Scalar(scalar) => scalar.storage_bytes(),
        PlaceType::Array(array) => array.element.storage_bytes(),
        PlaceType::Pointer { .. } | PlaceType::CommonCPointer { .. } => 8,
        PlaceType::CommonCObject { .. } => 1,
        PlaceType::Vector(_) | PlaceType::Mask(_) => 1,
    }
}

fn place_bit_field(place: &HirPlace) -> Option<crate::hir::BitFieldLayout> {
    place
        .projections
        .last()
        .and_then(|projection| match projection {
            HirPlaceProjection::Field { bit_field, .. }
            | HirPlaceProjection::DerefField { bit_field, .. } => *bit_field,
            HirPlaceProjection::Index { .. } => None,
        })
}

fn bit_mask_i32(width: u8) -> i32 {
    if width >= 32 {
        -1
    } else {
        ((1u32 << u32::from(width)) - 1) as i32
    }
}

fn binary_operand_ty(
    _op: HirBinaryOp,
    lhs: ValueType,
    rhs: ValueType,
) -> Result<ScalarType, CompileError> {
    let lhs = lhs
        .scalar()
        .ok_or_else(|| CompileError::new("binary MIR operand must be scalar"))?;
    let rhs = rhs
        .scalar()
        .ok_or_else(|| CompileError::new("binary MIR operand must be scalar"))?;
    if lhs == ScalarType::F64 || rhs == ScalarType::F64 {
        Ok(ScalarType::F64)
    } else if lhs == ScalarType::F32 || rhs == ScalarType::F32 {
        Ok(ScalarType::F32)
    } else if lhs == rhs {
        Ok(lhs)
    } else {
        Err(CompileError::new(
            "internal error: binary MIR operands were not normalized",
        ))
    }
}

fn map_unary_op(op: HirUnaryOp) -> Result<MirUnaryOp, CompileError> {
    match op {
        HirUnaryOp::Pos => Ok(MirUnaryOp::Pos),
        HirUnaryOp::Neg => Ok(MirUnaryOp::Neg),
        HirUnaryOp::Not => Ok(MirUnaryOp::Not),
        HirUnaryOp::BitNot => Err(CompileError::new(
            "internal error: bitwise not must use dedicated MIR lowering",
        )),
    }
}

fn map_binary_op(op: HirBinaryOp) -> MirBinaryOp {
    match op {
        HirBinaryOp::Or => MirBinaryOp::Or,
        HirBinaryOp::And => MirBinaryOp::And,
        HirBinaryOp::BitOr => MirBinaryOp::BitOr,
        HirBinaryOp::BitXor => MirBinaryOp::BitXor,
        HirBinaryOp::BitAnd => MirBinaryOp::BitAnd,
        HirBinaryOp::Eq => MirBinaryOp::Eq,
        HirBinaryOp::Ne => MirBinaryOp::Ne,
        HirBinaryOp::Lt => MirBinaryOp::Lt,
        HirBinaryOp::Le => MirBinaryOp::Le,
        HirBinaryOp::Gt => MirBinaryOp::Gt,
        HirBinaryOp::Ge => MirBinaryOp::Ge,
        HirBinaryOp::Add => MirBinaryOp::Add,
        HirBinaryOp::Sub => MirBinaryOp::Sub,
        HirBinaryOp::Shl => MirBinaryOp::Shl,
        HirBinaryOp::Shr => MirBinaryOp::Shr,
        HirBinaryOp::Mul => MirBinaryOp::Mul,
        HirBinaryOp::Div => MirBinaryOp::Div,
        HirBinaryOp::Rem => MirBinaryOp::Rem,
    }
}
